"""Train TTM or TTM-full: a fresh LoRA on Qwen3-8B with text-only inputs, three GPUs (DDP).

    torchrun --nproc_per_node 3 -m cotwatch.train.ttm_train --config configs/training/ttm.json \
        --data $COTWATCH_WORK/mixture/ttm --output $COTWATCH_WORK/runs/ttm

66,240 rows (the monitoring blocks of the MonitorAO mixture), 1,035 steps of 64 rows split
22/21/21 across ranks, gradients summed and normalised by the global answer-token count.
Validation every 250 steps on the text panel. Copied from the trainer that trained TTM-full;
TTM was trained with a later revision of the same file that is not recoverable (see README).
Changes: package imports, config/data/output from the command line, status and lock files
inside --output, no run-book notes, any number of GPUs dividing 64 rows as local_slice does.
"""


import os, sys, json, random, math, time, hashlib, datetime, fcntl, traceback, shutil, argparse
from pathlib import Path
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from ..paths import load_kwargs
from .monitorao_train import inspect_lora, memory_guard, utc, atomic, log
from ..readers.encoding import validate
from ..readers.injection import ActivationCache, injected, loss_numerator
from .distributed import DistributedObjective, local_slice
from .validation_panel import evaluate, panel, BASE, text_panel, evaluate_text
from .recipe import PKG, configs, lr_expected, digest

def milestone(message):
    print(utc() + ' ' + message, flush=True)

def sum_gradients(params):
    for p in params:
        assert p.grad is not None
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True, help='folder with train.jsonl and DATA_CARD.json')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--resume', type=Path)
    ap.add_argument('--speed-test', type=int)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.dry_run:
        c = configs(args.config)
        print(json.dumps({'run': c['name'], 'rows': c['rows'], 'steps': c['steps'], 'data': str(args.data), 'output': str(args.output), 'gpus': c['distributed']['world_size']}))
        print('dry run: nothing loaded, nothing written'); return
    rank = int(os.environ['RANK']); world = int(os.environ['WORLD_SIZE']); localrank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(localrank); dev = torch.device('cuda', localrank); torch.set_num_threads(4)
    dist.init_process_group('nccl', timeout=datetime.timedelta(hours=2))
    c = configs(args.config); c['data_dir'] = str(args.data); args.run = c['name']
    card = json.loads((args.data / 'DATA_CARD.json').read_text())
    steps = c['steps']; val_every = c['val']['every']; half = steps // 2
    assert c['rows'] == card['rows'] and c['steps'] * c['batch']['effective'] == c['rows']
    assert c['batch']['effective'] == 64 and c['batch']['micro'] == 2 and int(steps * c['schedule']['warmup_fraction']) >= 1
    if c.get('text_reader'):
        extra_vals = {steps} if steps % val_every else set()  # text readers: exactly every 250 steps plus the final step
    else:
        extra_vals = {s for s in [450, 1125, 2250] if s < steps} | ({steps} if steps % val_every else set())  # held-out cadence
    memory_guard(); out = args.output.resolve(); statusfile = out / ('status' + ('-speedtest' if args.speed_test else '') + '.json')
    lock = None
    if rank == 0:
        if args.resume: assert out.exists()
        else: assert not out.exists(), 'fresh output required'; out.mkdir(parents=True)
        lock = (out / 'run.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = out / 'source'; source.mkdir(exist_ok=True)
        files = sorted(PKG.rglob('*.py')) + [args.config]
        hashes = {}
        for f in files:
            target = source / f.name
            if not target.exists(): shutil.copy2(f, target)
            hashes[str(f)] = digest(f)
        atomic(out / 'code_bundle.json', hashes)
    dist.barrier(); torch.manual_seed(c['seed']); np.random.seed(c['seed']); random.seed(c['seed']); cfgsha = digest(args.config)
    state = {'run': args.run, 'job': os.environ.get('SLURM_JOB_ID', os.environ.get('JOB_ID', os.uname().nodename)), 'gpu': list(range(world)),
              'pid': os.getpid(), 'state': 'initializing', 'step': 0, 'max_steps': steps, 'recipe_steps': steps,
              'trainer_sha256': digest(Path(__file__)), 'config_sha256': cfgsha, 'mixture_sha256': card['sha256'], 'data_dir': c['data_dir'],
              'output': str(out), 'started_utc': utc(), 'last_val': None, 'best': None, 'stop_reason': None, 'world_size': world,
              'seed': c['seed'], 'speed_test': bool(args.speed_test)}
    if rank == 0:
        atomic(statusfile, state); log(out, 'start', **{k: v for k, v in state.items() if k != 'state'})
        milestone(f'{args.run} LAUNCHED: initializing torchrun3, data={card["sha256"]}, output={out}' + (f', speed_test={args.speed_test} steps' if args.speed_test else '') + '.')
    try:
        tok = AutoTokenizer.from_pretrained(str(BASE), **load_kwargs(BASE)); tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(str(BASE), dtype=torch.bfloat16, **load_kwargs(BASE)).to(dev)
        lc = c['lora']
        model = get_peft_model(model, LoraConfig(r=lc['r'], lora_alpha=lc['alpha'], lora_dropout=lc['dropout'], use_rslora=lc['use_rslora'], target_modules=lc['target_modules'], bias='none', task_type='CAUSAL_LM'), autocast_adapter_dtype=True)
        model.enable_input_require_grads(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); actual_lora = inspect_lora(model, c)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=c['optimizer']['lr'], betas=tuple(c['optimizer']['betas']), eps=c['optimizer']['eps'], weight_decay=c['optimizer']['weight_decay'])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_expected(c, step) / c['optimizer']['lr'])
        rows = [json.loads(l) for l in (Path(c['data_dir']) / 'train.jsonl').open()]
        assert len(rows) == c['rows']; assert all(validate(e, c) for e in rows); assert not c.get('robustness', {}).get('consistency_coefficient', 0.)
        cache = ActivationCache(model, c, out / 'activation_cache_disabled', enabled=False)
        yes = tok.encode('Yes', add_special_tokens=False); no = tok.encode('No', add_special_tokens=False); assert len(yes) == len(no) == 1
        cpu_rng = torch.get_rng_state(); cuda_rng = torch.cuda.get_rng_state(); model.train()
        probe = [max(rows, key=lambda e: len(e['ids']) + len(e['targets'])), max(rows, key=lambda e: len(e['context']))]
        vectors = [cache.get(e) for e in probe]; seen = set(); optimizer.zero_grad(set_to_none=True)
        with injected(model, c, probe, vectors, seen):
            n, d, a = loss_numerator(model, probe, yes[0], no[0], tok.pad_token_id); assert torch.isfinite(n); (n / d).backward()
        assert seen == set(c['injection']['oracle_layers']); assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        optimizer.zero_grad(set_to_none=True); del vectors, n, d; torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state(cuda_rng)
        ddp = DDP(DistributedObjective(model), device_ids=[localrank], broadcast_buffers=False)
        examples_seen = 0; tokens_seen = 0; best = None; start_step = 0
        vpanel = None
        if rank == 0 and not args.speed_test:
            vpanel = text_panel(c, tok) if c.get('text_reader') else panel(c, tok)
        def checkpoint(step, full=False):
            ck = out / f'checkpoints/step_{step:06d}'
            if rank == 0:
                ck.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ck)
                atomic(ck / 'runtime_contract.json', {'step': step, 'lora': actual_lora, 'injection': c['injection'], 'examples_seen': examples_seen, 'tokens_seen': tokens_seen, 'lr': optimizer.param_groups[0]['lr'], 'world_size': world, 'split': [22, 21, 21]})
            dist.barrier()
            if full:
                fullpath = out / f'full_states/step_{step:06d}'
                if rank == 0:
                    fullpath.mkdir(parents=True, exist_ok=True); model.save_pretrained(fullpath)
                dist.barrier(); torch.save(rng_state(), fullpath / f'rng_rank{rank}.pt')
                if rank == 0:
                    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'step': step, 'sampler_position': step * 64, 'examples_seen': examples_seen, 'tokens_seen': tokens_seen, 'best': best, 'last_val': state['last_val'], 'config_sha256': cfgsha, 'mixture_sha256': card['sha256'], 'world_size': world}, fullpath / 'training_state.pt')
                    atomic(fullpath / 'COMPLETE.json', {'step': step, 'sampler_position': step * 64, 'ranks': world})
                    active = sorted((out / 'full_states').glob('step_*'))
                    for old in active[:-2]:
                        target = out / '_superseded/full_states'; target.mkdir(parents=True, exist_ok=True); old.rename(target / old.name)
                dist.barrier()
            return ck
        def validation(step, ck):
            nonlocal best
            if rank == 0:
                path = out / f'val_step_{step:06d}.json'
                v = evaluate_text(model, tok, c, path, items=vpanel) if c.get('text_reader') else evaluate(model, tok, c, path, items=vpanel)
                log(out, 'validation', step=step, **v); state['last_val'] = {'step': step, **v}
                if best is None or v['mean_auc'] > best['mean_auc']:
                    best = {'step': step, **v, 'checkpoint': str(ck), 'adapter_sha256': digest(ck / 'adapter_model.safetensors'), 'scores': str(path), 'scores_sha256': digest(path)}
                    atomic(out / 'best.json', best); state['best'] = best
                atomic(statusfile, state)
            dist.barrier()
        if args.resume:
            full = args.resume.resolve(); assert (full / 'COMPLETE.json').exists()
            t = torch.load(full / 'training_state.pt', map_location='cpu', weights_only=False)
            assert t['config_sha256'] == cfgsha and t['mixture_sha256'] == card['sha256'] and t['world_size'] == world
            from safetensors.torch import load_file
            from peft import set_peft_model_state_dict
            set_peft_model_state_dict(model, load_file(str(full / 'adapter_model.safetensors')))
            optimizer.load_state_dict(t['optimizer']); scheduler.load_state_dict(t['scheduler']); start_step = t['step']; assert t['sampler_position'] == start_step * 64
            examples_seen = t['examples_seen']; tokens_seen = t['tokens_seen']; best = t['best']; state.update(best=best, last_val=t['last_val'], step=start_step)
            r = torch.load(full / f'rng_rank{rank}.pt', map_location='cpu', weights_only=False)
            random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch']); torch.cuda.set_rng_state(r['cuda'])
        elif not args.speed_test:
            ck = checkpoint(0); validation(0, ck)
        state['state'] = 'running'; start = time.monotonic(); losses = []; step_seconds = []
        last = args.speed_test if args.speed_test else steps
        for step in range(start_step + 1, last + 1):
            anon, limit = memory_guard()
            external_stop = torch.tensor(int(rank == 0 and (out / 'STOP').exists()), device=dev); dist.broadcast(external_stop, src=0)
            if int(external_stop): state.update(state='stopped', stop_reason='external_STOP'); break
            t_step = time.monotonic()
            batch = rows[(step - 1) * 64:step * 64]; assert len(batch) == 64
            local = batch[local_slice(64, world, rank)]; assert len(local) == [64 // world + (i < 64 % world) for i in range(world)][rank]
            norm = torch.tensor(sum(len(e['targets']) for e in local), device=dev, dtype=torch.float64); dist.all_reduce(norm, op=dist.ReduceOp.SUM); normalizer = int(norm)
            assert normalizer == sum(len(e['targets']) for e in batch)
            optimizer.zero_grad(set_to_none=True); model.train(); loss_sum = 0.; seen = set(); nt = 0; actual_rows = 0
            for j in range(0, len(local), 2):
                micro = local[j:j + 2]; vs = [cache.get(e) for e in micro]
                with ddp.no_sync(), injected(model, c, micro, vs, seen):
                    n, d, a = ddp(micro, yes[0], no[0], tok.pad_token_id); assert torch.isfinite(n); assert int(d) == a['supervised_tokens']
                    loss = n / normalizer; loss_sum += float(loss.detach()); loss.backward(); nt += a['decoder_tokens']; actual_rows += a['batch_rows']
                del vs, n, d, loss
            assert seen == set(c['injection']['oracle_layers']); sum_gradients(params)
            norm_grad = torch.nn.utils.clip_grad_norm_(params, c['optimizer']['clip']); assert torch.isfinite(norm_grad); optimizer.step(); scheduler.step()
            sums = torch.tensor([loss_sum, nt, actual_rows], device=dev, dtype=torch.float64); dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            loss_sum = float(sums[0]); assert int(sums[2]) == 64; examples_seen += 64; tokens_seen += int(sums[1]); elapsed = time.monotonic() - start
            step_seconds.append(time.monotonic() - t_step)
            if rank == 0:
                log(out, 'training', step=step, effective_batch=64, rank_split=[22, 21, 21], microbatch=2, counts=dict(__import__('collections').Counter(e['block'] for e in batch)), lr=optimizer.param_groups[0]['lr'], examples_seen=examples_seen, decoder_tokens=int(sums[1]), supervised_tokens=normalizer, tokens_seen=tokens_seen, subject_tokens=sum(len(e['context']) for e in batch), loss=loss_sum, grad_norm=float(norm_grad), seconds=elapsed, gradient_reduction='SUM', normalizer_reduction='SUM')
                state.update(step=step, updated_utc=utc(), anon_bytes=anon, memory_max_bytes=limit, eta_seconds=(steps - step) * elapsed / (step - start_step))
                atomic(statusfile, state); losses.append(loss_sum)
                if step == 50 and not args.speed_test: milestone(f'{args.run} FIRST50 losses: ' + json.dumps(losses) + '; mean=' + str(float(np.mean(losses))) + '; ETA_seconds=' + str(state['eta_seconds']))
            is_val = (step % val_every == 0 or step in extra_vals or step == steps) and not args.speed_test
            if is_val:
                ck = checkpoint(step); validation(step, ck)
            if (step % 1000 == 0 or step == steps) and not args.speed_test: checkpoint(step, full=True)
            if step == half and not args.speed_test:
                stop = torch.tensor(int(rank == 0 and state['last_val']['mean_auc'] < .55), device=dev); dist.broadcast(stop, src=0)
                if int(stop): state.update(state='stopped', stop_reason='validation_macro_below_0.55_at_half'); break
        else:
            state['state'] = 'completed'
        if args.speed_test and rank == 0:
            mean_all = float(np.mean(step_seconds)); mean_ex_first = float(np.mean(step_seconds[1:])) if len(step_seconds) > 1 else mean_all
            peak_alloc = torch.cuda.max_memory_allocated() / 2**30; peak_res = torch.cuda.max_memory_reserved() / 2**30
            report = {'run': args.run, 'speed_test_steps': len(step_seconds), 'seconds_per_step_all': mean_all, 'seconds_per_step_excluding_first': mean_ex_first,
                    'per_step_seconds': step_seconds, 'peak_gpu_allocated_gib': peak_alloc, 'peak_gpu_reserved_gib': peak_res, 'anon_bytes': anon, 'memory_max_bytes': limit,
                    'projected_full_run_seconds_all': mean_all * steps, 'projected_full_run_seconds_ex_first': mean_ex_first * steps,
                    'projected_full_run_hours_ex_first': mean_ex_first * steps / 3600, 'max_steps': steps}
            atomic(out / 'speed_test.json', report); log(out, 'speed_test', **{k: v for k, v in report.items() if k != 'per_step_seconds'})
            milestone(f'{args.run} SPEED TEST complete: {report["speed_test_steps"]} steps, {mean_ex_first:.3f} s/step (excl. first), peak GPU alloc {peak_alloc:.1f} GiB, projected full run {report["projected_full_run_hours_ex_first"]:.2f} h.')
        if not args.speed_test and rank == 0:
            state['updated_utc'] = utc(); atomic(statusfile, state); atomic(out / 'result.json', state)
            log(out, 'finished', state=state['state'], step=state['step'])
            milestone(f'{args.run} FINISHED state=' + state['state'] + ' step=' + str(state['step']) + (' best=' + json.dumps(state['best']) if state['best'] else ''))
    except BaseException as e:
        if rank == 0:
            state.update(state='held', stop_reason=f'{type(e).__name__}: {e}', updated_utc=utc()); atomic(statusfile, state); atomic(out / 'HOLD.json', state)
            milestone(f'ALARM {args.run}: ' + state['stop_reason'])
        traceback.print_exc(); raise
    finally:
        if dist.is_initialized(): dist.destroy_process_group()

if __name__ == '__main__':
    main()

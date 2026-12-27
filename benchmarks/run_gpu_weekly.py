"""Sequential RTX validation and last-week reruns; retains commands and exit codes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--bin', default='build-gpu-matrix/Release')
    parser.add_argument('--phase', choices=['tests', 'benchmarks', 'repeat', 'regression', 'tiles',
                                            'dashboard', 'batch', 'relu'],
                        required=True)
    parser.add_argument('--sdk', default='build-vulkan-asja/deps/sdk')
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    binaries = Path(args.bin).resolve()
    env = dict(os.environ)
    sdk = Path(args.sdk).resolve()
    env['VK_LAYER_PATH'] = str(sdk / 'Bin')
    if env.get('CUDA_PATH'):
        env['PATH'] = str(Path(env['CUDA_PATH']) / 'bin') + os.pathsep + env['PATH']
    env['VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC'] = 'true'
    env['MENSURFLOW_AUTOTUNE'] = 'off'
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    manifest = out / ('commands-' + args.phase + '.json')
    records = json.loads(manifest.read_text()) if args.phase == 'repeat' and manifest.exists() else []

    def run(name, command, **settings):
        if (out / name).is_file() and any(
            r['log'] == name and r['revision'] == revision and r['exit_code'] == 0 for r in records
        ) and (out / name).stat().st_size:
            print('Already complete', name, flush=True)
            return
        records[:] = [r for r in records if r['log'] != name]
        local = env | settings
        print('Running', name, flush=True)
        start = time.monotonic()
        with (out / name).open('w', encoding='utf-8') as log, (
            out / (Path(name).stem + '.stderr.log')
        ).open('w', encoding='utf-8') as errors:
            result = subprocess.run([str(x) for x in command], env=local, stdout=log, stderr=errors)
        records.append(dict(log=name, command=[str(x) for x in command], environment=settings,
                            revision=revision, exit_code=result.returncode, seconds=time.monotonic()-start))
        manifest.write_text(json.dumps(records, indent=2))
        print(name, 'exit', result.returncode, 'seconds', round(records[-1]['seconds'], 1), flush=True)

    if args.phase == 'tests':
        for staging in ['0', '1']:
            for family in ['level1', 'level2', 'matrix']:
                flags = ['--require-gpus'] if family == 'matrix' else ['--require-cuda', '--require-vulkan']
                run(f'{family}-strict-staging{staging}.log',
                    [binaries / f'gpu_{family}_test.exe', *flags, '--require-validation'],
                    MENSURFLOW_VULKAN_VALIDATION='1', MENSURFLOW_VULKAN_STAGING=staging)
    elif args.phase == 'regression':
        for schedule in ['serial', 'levels']:
            run(f'fork-join-{schedule}.log', [binaries / 'vulkan_test.exe',
                '--fork-join-demo', '--require-validation'], MENSURFLOW_VULKAN_VALIDATION='1',
                MENSURFLOW_VULKAN_SCHEDULE=schedule)
        run('ctest.log', ['ctest', '--test-dir', binaries.parent, '-C', 'Release', '--output-on-failure'],
            MENSURFLOW_VULKAN_VALIDATION='1')
    elif args.phase == 'tiles':
        tune = binaries / 'vulkan_matmul_tune_benchmark.exe'
        run('matmul-tiles-10-rounds.csv', [tune, '10'], MENSURFLOW_VULKAN_VALIDATION='0')
        run('matmul-tiles-validated.csv', [tune, '1', '--require-validation'],
            MENSURFLOW_VULKAN_VALIDATION='1', MENSURFLOW_VULKAN_STAGING='1')
    elif args.phase == 'dashboard':
        observe = binaries.parent / 'observability' / binaries.name / 'observe.exe'
        for device in ['cuda', 'vulkan']:
            for op in ['matmul', 'gemm', 'gemm_strided_batched']:
                run(f'observe-{op}-{device}.json',
                    [observe, 'run', '--op', op, '--device', device + ':0', '--execution', 'gpu',
                     '--sizes', '64,256', '--repeat', '9', '--kernel-calls', '10', '--check', '1'],
                    MENSURFLOW_VULKAN_VALIDATION='0')
    elif args.phase == 'relu':
        # CUDA relu: the kernel compile check, the strict test, then the benchmarks one at a time.
        run('cuda-jit-test.log', [binaries / 'cuda_jit_test.exe'])
        run('relu-strict.log', [binaries / 'gpu_relu_test.exe', '--require-cuda'])
        run('relu-benchmark.csv', [binaries / 'gpu_relu_benchmark.exe', '--rounds', '10'])
        run('relu-torch-benchmark.csv',
            [sys.executable, 'benchmarks/relu_torch_benchmark.py', '--rounds', '10'])
        observe = binaries.parent / 'observability' / binaries.name / 'observe.exe'
        run('observe-relu-cuda.json',
            [observe, 'run', '--op', 'relu', '--device', 'cuda:0', '--execution', 'gpu',
             '--sizes', '64,256,1024', '--repeat', '9', '--kernel-calls', '10', '--check', '1'])
    elif args.phase == 'batch':
        matrix_test = binaries / 'gpu_matrix_test.exe'
        for staging in ['0', '1']:
            run(f'batch-matrix-strict-staging{staging}.log',
                [matrix_test, '--require-gpus', '--require-validation'],
                MENSURFLOW_VULKAN_VALIDATION='1', MENSURFLOW_VULKAN_STAGING=staging)
        profile = Path('docs/benchmarks/tuning/asja-rtx3060-vulkan-2026-12-27.txt')
        run('matmul-profile-validated.csv',
            [binaries / 'vulkan_matmul_tune_benchmark.exe', '1', '--require-validation', profile],
            MENSURFLOW_VULKAN_VALIDATION='1', MENSURFLOW_VULKAN_STAGING='1')
        for pair, variants in enumerate([['baseline', 'candidate'], ['candidate', 'baseline']], 1):
            for variant in variants:
                suffix = '_baseline' if variant == 'baseline' else ''
                run(f'batch-{variant}-pass{pair}.csv',
                    [binaries / f'gpu_matrix_benchmark{suffix}.exe', '--batch-comparison', '5'],
                    MENSURFLOW_VULKAN_VALIDATION='0')
    else:
        env['MENSURFLOW_VULKAN_VALIDATION'] = '0'
        extra = ['--rounds', '7'] if args.phase == 'repeat' else []
        suffix = '-extra7' if extra else ''
        for family in ['level1', 'level2', 'matrix']:
            run(f'{family}-benchmark{suffix}.csv', [binaries / f'gpu_{family}_benchmark.exe', *extra])
        for family in ['level1', 'level2']:
            run(f'{family}-torch-benchmark{suffix}.csv',
                [sys.executable, f'benchmarks/blas/{family}_torch_benchmark.py', *extra])
        label = 'scheduling-10-rounds' if extra else 'scheduling'
        run(f'{label}.log', [binaries / 'scheduling_benchmark.exe', '--device', 'vulkan:0',
            '--rounds', '10' if extra else '5', '--csv', out / f'{label}.csv',
            '--markdown', out / f'{label}.md'])
    return int(any(r['exit_code'] for r in records))


if __name__ == '__main__':
    sys.exit(main())

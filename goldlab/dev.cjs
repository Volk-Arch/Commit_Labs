const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const root = __dirname;
const candidates = [
  path.join(root, '..', '.venv', 'Scripts', 'python.exe'),
  path.join(root, '.venv', 'Scripts', 'python.exe'),
  path.join(root, '..', '.venv', 'bin', 'python'),
  path.join(root, '.venv', 'bin', 'python'),
];
const python = candidates.find(fs.existsSync) || 'python';
const args = [];
for (let i = 0; i < process.argv.length - 2; i++) {
  const arg = process.argv[i + 2];
  if (arg === '--host') {
    args.push('--lan');
    if (process.argv[i + 3] && !process.argv[i + 3].startsWith('--')) i++;
  } else if (arg.startsWith('--host=')) args.push('--lan');
  else args.push(arg);
}
if (!args.includes('--no-browser')) args.push('--no-browser');
const child = spawn(python, ['-B', '-m', 'goldlab', ...args], { cwd: root, stdio: 'inherit' });
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal));
child.on('error', error => { console.error(error.message); process.exitCode = 1; });
child.on('exit', (code, signal) => { process.exitCode = code ?? (signal ? 1 : 0); });

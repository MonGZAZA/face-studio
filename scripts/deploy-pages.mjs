// Builds the site for GitHub Pages (served from /<repo>/) and publishes dist/ as the gh-pages branch of the origin remote.
// Usage: npm run deploy:pages   (the repository's Pages source must be "Deploy from a branch: gh-pages / root").
import { execFileSync } from 'node:child_process';
import { writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';

// npm is a .cmd on Windows (needs a shell); git is run directly so arguments with spaces stay whole.
const run = (cmd, args, opts = {}) => execFileSync(cmd, args, { stdio: 'inherit', shell: cmd === 'npm' && process.platform === 'win32', ...opts });
const out = (cmd, args) => execFileSync(cmd, args, { encoding: 'utf8' }).trim();

const remote = out('git', ['remote', 'get-url', 'origin']);
const repo = remote.replace(/\.git$/, '').split('/').pop();
const base = `/${repo}/`;
console.log(`Building for ${base} ...`);
run('npm', ['run', 'build'], { env: { ...process.env, BASE_PATH: base, MSYS_NO_PATHCONV: '1' } });

const dist = join(process.cwd(), 'dist');
writeFileSync(join(dist, '.nojekyll'), ''); // serve files as they are (no Jekyll processing)
const sha = out('git', ['rev-parse', '--short', 'HEAD']);
rmSync(join(dist, '.git'), { recursive: true, force: true });
const g = (...a) => run('git', ['-c', 'core.autocrlf=false', ...a], { cwd: dist });
g('init', '-q', '-b', 'gh-pages');
g('add', '-A');
g('commit', '-q', '-m', `Deploy ${sha}`);
g('push', '-f', remote, 'gh-pages');
rmSync(join(dist, '.git'), { recursive: true, force: true });
console.log(`Published ${sha}: https://${remote.split('/').slice(-2, -1)[0].toLowerCase()}.github.io/${repo}/`);

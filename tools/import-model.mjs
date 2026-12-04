// Maintainer-only exporter. The shipped crate never executes JavaScript.
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const revision = '1c9faae8bae7ea8a45835cf6409d2160e78fcf64';
const checkout = resolve(process.argv[2] ?? '.');
const git = (...args) => execFileSync('git', ['-C', checkout, ...args], { encoding: 'utf8' }).trim();
if (git('rev-parse', 'HEAD') !== revision || git('status', '--porcelain', '--untracked-files=no')) {
  throw new Error(`Expected an unmodified vercel-labs/gpu-lexer checkout at ${revision}`);
}
const core = name => import(pathToFileURL(resolve(checkout, 'packages/core/src', name)));
const { promotedModel } = await core('model.generated.js');
const { createTreeShader } = await core('tree-shader.js');
const { preparePromotedWeights } = await core('weights.js');
const out = new URL('../model/', import.meta.url);
mkdirSync(out, { recursive: true });
const weights = preparePromotedWeights();
const bytes = Buffer.alloc(weights.length * 4);
weights.forEach((value, i) => bytes.writeFloatLE(value, i * 4));
writeFileSync(new URL('weights.f32le', out), bytes);
writeFileSync(new URL('model.wgsl', out), createTreeShader(promotedModel).replaceAll('\r\n', '\n').trim() + '\n');
// Keep the native portability fix reproducible when refreshing the embedded shader.
execFileSync('git', ['apply', '--no-index', 'tools/portable-descent.patch'], {
  cwd: fileURLToPath(new URL('../', import.meta.url)),
});
for (const file of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) {
  copyFileSync(resolve(checkout, file), new URL(file, out));
}

// Generate a parity fixture with the upstream JS reference implementation,
// independently of the shader and Rust runtime. See docs/development.md.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { execFileSync } from 'node:child_process';
const checkout = resolve(process.argv[2]);
if (execFileSync('git', ['-C', checkout, 'rev-parse', 'HEAD'], {encoding:'utf8'}).trim() !== '1c9faae8bae7ea8a45835cf6409d2160e78fcf64') throw new Error('Wrong upstream revision');
const load = path => import(pathToFileURL(resolve(checkout, 'packages', path)));
const { prepareTreeSource } = await load('core/src/prepare-tree.js');
const { treeFeatureIndices } = await load('core/src/tree-features.js');
const { treeProbabilities } = await load('training/src/tree-model.js');
const { dequantizeTensors } = await load('training/src/quantization.js');
const { syntaxClassNames } = await load('core/src/constants.js');
const read = name => readFileSync(resolve(checkout, 'packages/training/active', name));
const metadata = JSON.parse(read('model-active.json'));
const model = dequantizeTensors(read('weights-int5-active.bin'), metadata.quantization);
const source = '// λ 🦀\r\nfn main() {\n    let greeting = "你好";\n    println!("{}", greeting);\n    return 42;\n}\n';
const [data, ranges, , count] = prepareTreeSource(source);
const features = Array.from({ length: count }, (_, i) => treeFeatureIndices(data, i));
const probabilities = treeProbabilities(model, { features }, {
  hiddenSize: metadata.hiddenSize, classifierSize: metadata.architecture.classifierDimensions,
});
const spans = [];
let start = 0;
probabilities.forEach((values, i) => {
  const best = Math.max(...values);
  const className = syntaxClassNames[values.indexOf(best)];
  const level = Math.min(15, Math.floor(16 * best)) + 1;
  const end = start + Buffer.byteLength(source.slice(ranges[2*i], ranges[2*i+1]));
  const prev = spans.at(-1);
  if (prev && prev[2] === className) {
    prev[1] = end; prev[3] = Math.min(prev[3], level);
  } else spans.push([start, end, className, level]);
  start = end;
});
const dir = new URL('../tests/fixtures/', import.meta.url);
mkdirSync(dir, { recursive: true });
writeFileSync(new URL('source.txt', dir), source);
writeFileSync(new URL('reference.tsv', dir), spans.map(s => s.join('\t')).join('\n') + '\n');

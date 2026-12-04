struct Params { stream_count: u32, first_block: u32, block_count: u32, tree_nodes: u32, }
struct TreeStream { part_start: u32, part_count: u32, block_start: u32, block_count: u32, tree_offset: u32, tree_power: u32, }
struct TreeBlock { part_start: u32, part_count: u32, block_stream: u32, local_index: u32, }
@group(0) @binding(0) var<storage, read> features: array<u32>;
@group(0) @binding(1) var<storage, read_write> labels: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> streams: array<TreeStream>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> leaf_states: array<f32>;
@group(0) @binding(6) var<storage, read_write> tree_up: array<f32>;
@group(0) @binding(7) var<storage, read> reserved_7: array<u32>;
@group(0) @binding(8) var<storage, read> reserved_8: array<u32>;
@group(0) @binding(9) var<storage, read> blocks: array<TreeBlock>;
@group(0) @binding(11) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(12) var<storage, read_write> hybrid_neighbors: array<vec2<u32>>;
// The same buffer as weights, read four at a time by the classifier heads.
@group(0) @binding(13) var<storage, read> weights4: array<vec4<f32>>;
var<workgroup> hybrid_work: array<vec4<f32>, 1024>;
var<workgroup> local_tree: array<f32, 2016>;
var<workgroup> classifier_leaves: array<f32, 256>;
var<workgroup> classifier_auxiliary: array<f32, 128>;
var<workgroup> classifier_projected: array<f32, 1408>;
var<workgroup> classifier_scores: array<f32, 72>;
var<workgroup> neighbor_scan: array<u32, 256>;

fn flat_group(id: vec3<u32>) -> u32 { return id.x + id.y * 65535u; }
fn flat_id(id: vec3<u32>) -> u32 { return id.x + id.y * 4194240u; }
fn sigmoid(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }
fn store_projected(at: u32, projected: vec4<f32>) {
  classifier_projected[at] = projected.x;
  classifier_projected[at + 1u] = projected.y;
  classifier_projected[at + 2u] = projected.z;
  classifier_projected[at + 3u] = projected.w;
}
fn styled_part(block: TreeBlock, part: u32) -> bool {
  if (part >= block.part_count) { return false; }
  let kind = features[(block.part_start + part) * 2u] & 3u;
  return kind != 1u && kind != 2u;
}
fn raw_state(token: u32, start: u32, end: u32, h: u32) -> f32 {
  if (token < start || token >= end) { return 0.0; }
  let packed = features[token * 2u];
  let context = features[token * 2u + 1u];
  let kind = packed & 3u;
  var sum = weights[25648u + kind * 32u + h];
  sum += weights[25648u + (4u + ((packed >> 2u) & 7u)) * 32u + h];
  sum += weights[25648u + (12u + ((packed >> 5u) & 127u)) * 32u + h];
  sum += weights[25648u + (140u + ((packed >> 12u) & 127u)) * 32u + h];
  if (kind == 0u) {
    sum += weights[25648u + (268u + ((packed >> 19u) & 255u)) * 32u + h];
    sum += weights[25648u + (524u + ((context >> 15u) & 127u)) * 32u + h];
  }
  let flag_offset = 652u;
  let flags = context & 127u;
  for (var bit = 0u; bit < 7u; bit++) {
    if ((flags & (1u << bit)) != 0u) {
      sum += weights[25648u + (flag_offset + bit) * 32u + h];
    }
  }
  let previous_pair = (context >> 7u) & 15u;
  let next_pair = (context >> 11u) & 15u;
  if (previous_pair != 0u) {
    sum += weights[25648u + (659u + previous_pair - 1u) * 32u + h];
  }
  if (next_pair != 0u) {
    sum += weights[25648u + (673u + next_pair - 1u) * 32u + h];
  }
  let previous_symbol_pair = (context >> 22u) & 31u;
  let next_symbol_pair = (context >> 27u) & 31u;
  if (previous_symbol_pair != 0u) {
    sum += weights[25648u + (687u + previous_symbol_pair - 1u) * 32u + h];
  }
  if (next_symbol_pair != 0u) {
    sum += weights[25648u + (718u + next_symbol_pair - 1u) * 32u + h];
  }
  return sum;
}

// Raw embeddings of the current block's parts are cached in hybrid_work[.w];
// parts outside the block (window edges and distant neighbors) are computed.
fn block_raw_state(token: u32, block: TreeBlock, start: u32, end: u32, h: u32) -> f32 {
  if (token >= block.part_start && token < block.part_start + block.part_count) {
    return hybrid_work[(token - block.part_start) * 32u + h].w;
  }
  return raw_state(token, start, end, h);
}

fn local_state(token: u32, block: TreeBlock, h: u32, start: u32, end: u32, neighbors: vec2<f32>) -> f32 {
  var sum = weights[22352u + h];
  for (var d = 0u; d < 5u; d++) {
    if (token + d >= start + 2u && token + d < end + 2u) {
      sum += block_raw_state(token + d - 2u, block, start, end, h) *
        weights[18288u + d * 32u + h];
    }
  }
  sum += block_raw_state(bitcast<u32>(neighbors.x), block, start, end, h) * weights[22288u + h];
  sum += block_raw_state(bitcast<u32>(neighbors.y), block, start, end, h) * weights[22320u + h];
  return tanh(sum);
}

fn affine_at(part: u32, h: u32) -> vec2<f32> {
  var input = weights[23152u + h];
  var gate = weights[50640u + h];
  for (var c = 0u; c < 32u; c++) {
    let value = hybrid_work[part * 32u + c].x;
    input += value * weights[49616u + c * 32u + h];
    gate += value * weights[15296u + c * 32u + h];
  }
  let a = sigmoid(gate);
  return vec2<f32>(a, (1.0 - a) * tanh(input));
}

fn merge_state(left: f32, right: f32, left_cross: f32, right_cross: f32, h: u32, depth: u32) -> f32 {
  let scale = min(depth, 11u) * 32u + h;
  let mixed = tanh(
    left * weights[18832u + scale] +
    right * weights[19216u + scale] +
    left_cross * weights[22768u + scale] +
    right_cross * weights[19984u + scale] +
    weights[20368u + scale]
  );
  let boundary = select(right, left, h < 16u);
  return (mixed + boundary) * 0.5;
}

fn descend_state(
  parent: f32, own: f32, sibling: f32,
  parent_cross: f32, own_cross: f32, sibling_cross: f32,
  h: u32, depth: u32, right: bool,
) -> f32 {
  let scale = min(depth, 11u) * 32u + h;
  let bias = select(weights[22384u + scale], weights[19600u + scale], right);
  let mixed = tanh(
    parent * weights[21904u + scale] +
    own * weights[18448u + scale] +
    sibling * weights[20752u + scale] +
    parent_cross * weights[21136u + scale] +
    own_cross * weights[21520u + scale] +
    sibling_cross * weights[23184u + scale] + bias
  );
  let skip = sigmoid(weights[17904u + scale]);
  return parent * skip + mixed * (1.0 - skip);
}

// Leaves each block part's local state in hybrid_work[part * hidden + h].x
// and its affine scan pair in .y and .z.
// The scan and mix passes both recompute it instead of round-tripping
// token_count * hidden f32 values through a storage buffer. Each part's raw
// embedding is computed once into .w and shared by its five-part windows and
// nonspace-neighbor lookups; the arithmetic order is unchanged.
fn load_local_states(index: u32, block: TreeBlock, stream: TreeStream, lane_index: u32) {
  let h = lane_index & 31u;
  let token_lane = lane_index >> 5u;
  if (lane_index < block.part_count) {
    let token = block.part_start + lane_index;
    var previous = hybrid_neighbors[index].y;
    var next = hybrid_neighbors[index].x;
    for (var i = token; i > block.part_start; i--) {
      let kind = features[(i - 1u) * 2u] & 3u;
      if (kind != 1u && kind != 2u) { previous = i - 1u; break; }
    }
    for (var i = token + 1u; i < block.part_start + block.part_count; i++) {
      let kind = features[i * 2u] & 3u;
      if (kind != 1u && kind != 2u) { next = i; break; }
    }
    hybrid_work[lane_index * 32u].y = bitcast<f32>(previous);
    hybrid_work[lane_index * 32u].z = bitcast<f32>(next);
  }
  // A vector-component store may rewrite the whole vec4, so the .yz neighbor
  // stores and the .w cache stores to the same element need separate phases.
  workgroupBarrier();
  let end = stream.part_start + stream.part_count;
  for (var i = token_lane; i < block.part_count; i += 4u) {
    hybrid_work[i * 32u + h].w = raw_state(block.part_start + i, stream.part_start, end, h);
  }
  workgroupBarrier();
  for (var i = token_lane; i < block.part_count; i += 4u) {
    hybrid_work[i * 32u + h].x = local_state(block.part_start + i, block, h, stream.part_start, end,
      hybrid_work[i * 32u].yz);
  }
  workgroupBarrier();
  for (var i = token_lane; i < block.part_count; i += 4u) {
    let pair = affine_at(i, h);
    hybrid_work[i * 32u + h].y = pair.x;
    hybrid_work[i * 32u + h].z = pair.y;
  }
  workgroupBarrier();
}

@compute @workgroup_size(64)
fn hybrid_neighbor_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = flat_id(id);
  if (index >= params.block_count) { return; }
  let block = blocks[index];
  var first = 0xffffffffu;
  var last = 0xffffffffu;
  for (var i = 0u; i < block.part_count; i++) {
    let token = block.part_start + i;
    let kind = features[token * 2u] & 3u;
    if (kind != 1u && kind != 2u) {
      if (first == 0xffffffffu) { first = token; }
      last = token;
    }
  }
  hybrid_neighbors[index] = vec2<u32>(first, last);
}

// An exclusive max-scan over a stream's blocks. Forward, it leaves each block
// the last nonspace part before it, stored as part + 1 so that zero means
// "none". In reverse it leaves the first nonspace part after it, stored
// bit-inverted so that "none" (0xffffffff) is zero and the nearest part is the
// largest. Integer-only, so results match a serial walk.
fn neighbor_prefix_scan(stream: TreeStream, lane: u32, reverse: bool) {
  var carry = 0u;
  for (var chunk = 0u; chunk < stream.block_count; chunk += 256u) {
    let valid = chunk + lane < stream.block_count;
    let b = stream.block_start + select(chunk + lane, stream.block_count - 1u - chunk - lane, reverse);
    var value = 0u;
    if (valid) { value = select(hybrid_neighbors[b].y + 1u, ~hybrid_neighbors[b].x, reverse); }
    neighbor_scan[lane] = value;
    for (var step = 1u; step < 256u; step = step << 1u) {
      workgroupBarrier();
      var previous = 0u;
      if (lane >= step) { previous = neighbor_scan[lane - step]; }
      workgroupBarrier();
      value = max(value, previous);
      neighbor_scan[lane] = value;
    }
    workgroupBarrier();
    var before = carry;
    if (lane > 0u) { before = max(carry, neighbor_scan[lane - 1u]); }
    if (valid) {
      if (reverse) { hybrid_neighbors[b].x = ~before; } else { hybrid_neighbors[b].y = before - 1u; }
    }
    carry = max(carry, neighbor_scan[255u]);
    workgroupBarrier();
  }
}

// One workgroup per stream gives each block its nearest nonspace parts outside it.
@compute @workgroup_size(256)
fn hybrid_neighbor_prefixes(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let index = flat_group(group);
  if (index >= params.stream_count) { return; }
  let stream = streams[index];
  neighbor_prefix_scan(stream, local.x, false);
  // A component store may rewrite the whole vec2; make the .y stores visible
  // before other invocations store .x into the same elements.
  storageBarrier(); workgroupBarrier();
  neighbor_prefix_scan(stream, local.x, true);
}

@compute @workgroup_size(128)
fn hybrid_scan_blocks(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let index = flat_group(group);
  if (index >= params.block_count) { return; }
  let block = blocks[index];
  let stream = streams[block.block_stream];
  let h = local.x & 31u;
  let token_lane = local.x >> 5u;
  load_local_states(index, block, stream, local.x);
  if (token_lane == 0u) {
    var forward = vec2<f32>(1.0, 0.0);
    for (var i = 0u; i < block.part_count; i++) {
      let value = hybrid_work[i * 32u + h];
      forward = vec2<f32>(value.y * forward.x, value.y * forward.y + value.z);
    }
    var reverse = vec2<f32>(1.0, 0.0);
    for (var i = block.part_count; i > 0u; i--) {
      let value = hybrid_work[(i - 1u) * 32u + h];
      reverse = vec2<f32>(value.y * reverse.x, value.y * reverse.y + value.z);
    }
    let at = (index * 32u + h) * 4u;
    scratch[at] = forward.x;
    scratch[at + 1u] = forward.y;
    scratch[at + 2u] = reverse.x;
    scratch[at + 3u] = reverse.y;
  }
}

@compute @workgroup_size(256)
fn hybrid_scan_prefixes(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let index = flat_group(group);
  let stream_index = index >> 2u;
  if (stream_index >= params.stream_count) { return; }
  let stream = streams[stream_index];
  let lane = local.x & 31u;
  let h = (index & 3u) * 8u + (local.x >> 5u);
  var forward_carry = 0.0;
  var reverse_carry = 0.0;
  for (var chunk = 0u; chunk < stream.block_count; chunk += 32u) {
    let forward_index = chunk + lane;
    let reverse_index = stream.block_count - 1u - forward_index;
    let valid = forward_index < stream.block_count;
    let forward_at = ((stream.block_start + forward_index) * 32u + h) * 4u;
    let reverse_at = ((stream.block_start + reverse_index) * 32u + h) * 4u;
    var value = vec4<f32>(1.0, 0.0, 1.0, 0.0);
    if (valid) {
      value = vec4<f32>(scratch[forward_at], scratch[forward_at + 1u],
        scratch[reverse_at + 2u], scratch[reverse_at + 3u]);
    }
    hybrid_work[local.x] = value;
    for (var step = 1u; step < 32u; step = step << 1u) {
      workgroupBarrier();
      var previous = vec4<f32>(1.0, 0.0, 1.0, 0.0);
      if (lane >= step) { previous = hybrid_work[local.x - step]; }
      workgroupBarrier();
      value = vec4<f32>(value.x * previous.x, value.x * previous.y + value.y,
        value.z * previous.z, value.z * previous.w + value.w);
      hybrid_work[local.x] = value;
    }
    workgroupBarrier();
    var before = vec4<f32>(1.0, 0.0, 1.0, 0.0);
    if (lane > 0u) { before = hybrid_work[local.x - 1u]; }
    if (valid) {
      scratch[forward_at + 1u] = before.x * forward_carry + before.y;
      scratch[reverse_at + 3u] = before.z * reverse_carry + before.w;
    }
    let total = hybrid_work[local.x | 31u];
    forward_carry = total.x * forward_carry + total.y;
    reverse_carry = total.z * reverse_carry + total.w;
    workgroupBarrier();
  }
}

@compute @workgroup_size(128)
fn hybrid_mix_tree_up(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let index = flat_group(group);
  if (index >= params.block_count) { return; }
  let block = blocks[index];
  let stream = streams[block.block_stream];
  let h = local.x & 31u;
  let token_lane = local.x >> 5u;
  load_local_states(index, block, stream, local.x);
  if (token_lane == 0u) {
    let summary = (index * 32u + h) * 4u;
    var state = scratch[summary + 1u];
    for (var i = 0u; i < block.part_count; i++) {
      let at = i * 32u + h;
      let value = hybrid_work[at];
      state = value.y * state + value.z;
      hybrid_work[at].w = state;
    }
    state = scratch[summary + 3u];
    for (var i = block.part_count; i > 0u; i--) {
      let at = (i - 1u) * 32u + h;
      let value = hybrid_work[at];
      state = value.y * state + value.z;
      hybrid_work[at].z = state;
    }
  }
  workgroupBarrier();
  for (var i = token_lane; i < block.part_count; i += 4u) {
    let token = block.part_start + i;
    // .x still holds this part's local state: later steps only write .y-.w.
    var sum = hybrid_work[i * 32u + h].x + weights[25616u + h];
    let column = 23568u + h;
    for (var c = 0u; c < 32u; c++) {
      let context = hybrid_work[i * 32u + c];
      sum += context.w * weights[column + c * 32u] + context.z * weights[column + (32u + c) * 32u];
    }
    let leaf = tanh(sum);
    hybrid_work[i * 32u + h].y = leaf;
    leaf_states[token * 32u + h] = leaf;
  }
  workgroupBarrier();
  var width = 32u;
  var valid = block.part_count;
  var depth = 0u;
  loop {
    if (width <= 1u) { break; }
    let parent_width = width / 2u;
    for (var parent = token_lane; parent < parent_width; parent += 4u) {
      let child = parent * 2u;
      var merged = 0.0;
      if (child < valid) {
        let left_at = child * 32u;
        let input_y = (depth & 1u) == 0u;
        let left = select(hybrid_work[left_at + h].x, hybrid_work[left_at + h].y, input_y);
        merged = left;
        if (child + 1u < valid) {
          let right_at = (child + 1u) * 32u;
          let partner = h ^ (1u << depth);
          merged = merge_state(left,
            select(hybrid_work[right_at + h].x, hybrid_work[right_at + h].y, input_y),
            select(hybrid_work[left_at + partner].x, hybrid_work[left_at + partner].y, input_y),
            select(hybrid_work[right_at + partner].x, hybrid_work[right_at + partner].y, input_y), h, depth);
        }
      }
      if ((depth & 1u) == 0u) { hybrid_work[parent * 32u + h].x = merged; }
      else { hybrid_work[parent * 32u + h].y = merged; }
    }
    workgroupBarrier();
    width = parent_width;
    valid = (valid + 1u) / 2u;
    depth += 1u;
  }
  let node = stream.tree_offset + stream.tree_power - 1u + block.local_index;
  if (token_lane == 0u) {
    tree_up[node * 32u + h] = hybrid_work[h].x;
  }
}

@compute @workgroup_size(256)
fn tree_global(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let stream_index = flat_group(group);
  let h = local.x & 31u;
  let node_lane = local.x >> 5u;
  if (stream_index >= params.stream_count) { return; }
  let stream = streams[stream_index];
  let leaf_base = stream.tree_offset + stream.tree_power - 1u;
  for (var index = stream.block_count + node_lane; index < stream.tree_power; index += 8u) {
    tree_up[(leaf_base + index) * 32u + h] = 0.0;
  }
  storageBarrier(); workgroupBarrier();
  var width = stream.tree_power;
  var valid = stream.block_count;
  var depth = 5u;
  loop {
    if (width <= 1u) { break; }
    let parent_width = width / 2u;
    let parent_base = stream.tree_offset + parent_width - 1u;
    let child_base = stream.tree_offset + width - 1u;
    let partner = h ^ (1u << min(depth, 4u));
    for (var index = node_lane; index < parent_width; index += 8u) {
      let child = index * 2u;
      var value = 0.0;
      if (child < valid) {
        let left = tree_up[(child_base + child) * 32u + h];
        value = left;
        if (child + 1u < valid) {
          value = merge_state(left, tree_up[(child_base + child + 1u) * 32u + h],
            tree_up[(child_base + child) * 32u + partner],
            tree_up[(child_base + child + 1u) * 32u + partner], h, depth);
        }
      }
      tree_up[(parent_base + index) * 32u + h] = value;
    }
    storageBarrier(); workgroupBarrier();
    width = parent_width;
    valid = (valid + 1u) / 2u;
    depth += 1u;
  }
  if (node_lane == 0u) {
    scratch[stream.tree_offset * 32u + h] = tree_up[stream.tree_offset * 32u + h];
  }
  storageBarrier(); workgroupBarrier();
  width = 1u;
  var down_depth = 4u + (31u - countLeadingZeros(stream.tree_power));
  loop {
    if (width >= stream.tree_power) { break; }
    let parent_base = stream.tree_offset + width - 1u;
    let child_base = stream.tree_offset + width * 2u - 1u;
    let child_span = stream.tree_power / (width * 2u);
    let child_valid = (stream.block_count + child_span - 1u) / child_span;
    for (var index = node_lane; index < width; index += 8u) {
      let child = index * 2u;
      if (child >= child_valid) { continue; }
      let parent = scratch[(parent_base + index) * 32u + h];
      let left = tree_up[(child_base + child) * 32u + h];
      if (child + 1u < child_valid) {
        let right = tree_up[(child_base + child + 1u) * 32u + h];
        let partner = h ^ (1u << min(down_depth, 4u));
        let parent_cross = scratch[(parent_base + index) * 32u + partner];
        let left_cross = tree_up[(child_base + child) * 32u + partner];
        let right_cross = tree_up[(child_base + child + 1u) * 32u + partner];
        scratch[(child_base + child) * 32u + h] = descend_state(parent, left, right, parent_cross, left_cross, right_cross, h, down_depth, false);
        scratch[(child_base + child + 1u) * 32u + h] = descend_state(parent, right, left, parent_cross, right_cross, left_cross, h, down_depth, true);
      } else {
        scratch[(child_base + child) * 32u + h] = parent;
      }
    }
    storageBarrier(); workgroupBarrier();
    width *= 2u;
    down_depth = select(0u, down_depth - 1u, down_depth > 0u);
  }
}

@compute @workgroup_size(64)
fn tree_down_classify(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  // Classification is dispatched in chunks of blocks; see runTree in gpu.js.
  let block_index = params.first_block + flat_group(group);
  if (block_index >= params.block_count) { return; }
  let block = blocks[block_index];
  let stream = streams[block.block_stream];
  // Both halves of the workgroup share each tree level: a half takes alternate
  // nodes, so a node's two children stay with the same 32 channel lanes.
  let tree_channel = local.x % 32u;
  let tree_half = local.x / 32u;
  for (var part = tree_half; part < block.part_count; part += 2u) {
    local_tree[(31u + part) * 32u + tree_channel] =
      leaf_states[(block.part_start + part) * 32u + tree_channel];
  }
  workgroupBarrier();
  var width = 32u;
  var valid = block.part_count;
  var depth = 0u;
  loop {
    if (width <= 1u) { break; }
    let parent_width = width / 2u;
    let parent_base = parent_width - 1u;
    let child_base = width - 1u;
    {
      for (var parent = tree_half; parent < parent_width; parent += 2u) {
        let child = parent * 2u;
        var merged = 0.0;
        if (child < valid) {
          let left = local_tree[(child_base + child) * 32u + tree_channel];
          merged = left;
          if (child + 1u < valid) {
            let partner = tree_channel ^ (1u << depth);
            merged = merge_state(left, local_tree[(child_base + child + 1u) * 32u + tree_channel],
              local_tree[(child_base + child) * 32u + partner],
              local_tree[(child_base + child + 1u) * 32u + partner], tree_channel, depth);
          }
        }
        local_tree[(parent_base + parent) * 32u + tree_channel] = merged;
      }
    }
    workgroupBarrier();
    width = parent_width;
    valid = (valid + 1u) / 2u;
    depth += 1u;
  }
  if (tree_half == 0u) {
    let node = stream.tree_offset + stream.tree_power - 1u + block.local_index;
    local_tree[tree_channel] = scratch[node * 32u + tree_channel];
  }
  workgroupBarrier();
  width = 1u;
  depth = 4u;
  loop {
    if (width >= 32u) { break; }
    let parent_base = width - 1u;
    let child_base = width * 2u - 1u;
    let child_span = 32u / (width * 2u);
    let child_valid = (block.part_count + child_span - 1u) / child_span;
    {
      for (var parent_index = tree_half; parent_index < width; parent_index += 2u) {
        let child = parent_index * 2u;
        if (child >= child_valid) { continue; }
        let parent = local_tree[(parent_base + parent_index) * 32u + tree_channel];
        let left = local_tree[(child_base + child) * 32u + tree_channel];
        if (child + 1u < child_valid) {
          let right = local_tree[(child_base + child + 1u) * 32u + tree_channel];
          let partner = tree_channel ^ (1u << depth);
          let parent_cross = local_tree[(parent_base + parent_index) * 32u + partner];
          let left_cross = local_tree[(child_base + child) * 32u + partner];
          let right_cross = local_tree[(child_base + child + 1u) * 32u + partner];
          classifier_projected[child * 32u + tree_channel] = descend_state(
            parent, left, right, parent_cross, left_cross, right_cross, tree_channel, depth, false);
          classifier_projected[(child + 1u) * 32u + tree_channel] = descend_state(
            parent, right, left, parent_cross, right_cross, left_cross, tree_channel, depth, true);
        } else {
          classifier_projected[child * 32u + tree_channel] = parent;
        }
      }
    }
    // Partner lanes still read the old child states. Stage one level (at most
    // 32 * 32 floats) in the classifier's idle scratch, then commit together.
    workgroupBarrier();
    for (var i = local.x; i < child_valid * 32u; i += 64u) {
      local_tree[child_base * 32u + i] = classifier_projected[i];
    }
    workgroupBarrier();
    width *= 2u;
    depth = select(0u, depth - 1u, depth > 0u);
  }

  // The classifier reads each part's tree context from local_tree and its leaf
  // state from classifier_leaves, both in workgroup memory, instead of copying
  // them into an array per thread.
  let slot = local.x / 8u;
  let lane = local.x % 8u;
  for (var batch = 0u; batch < 4u; batch++) {
    let part = batch * 8u + slot;
    let token = block.part_start + part;
    let token_valid = part < block.part_count;
    let styled = styled_part(block, part);
    for (var feature_channel = lane; styled && feature_channel < 32u; feature_channel += 8u) {
      classifier_leaves[slot * 32u + feature_channel] = leaf_states[token * 32u + feature_channel];
    }
    workgroupBarrier();
    let leaf = slot * 32u;
    let context = (31u + part) * 32u;
    for (var q = lane; styled && q < 4u; q += 8u) {
      var value = weights4[256u + q];
      let row = 0u + q * 64u;
      for (var feature_channel = 0u; feature_channel < 32u; feature_channel++) {
        value += weights4[row + feature_channel] * classifier_leaves[leaf + feature_channel] +
          weights4[row + 32u + feature_channel] * local_tree[context + feature_channel];
      }
      let at = slot * 16u + q * 4u;
      classifier_auxiliary[at] = sigmoid(value.x);
      classifier_auxiliary[at + 1u] = sigmoid(value.y);
      classifier_auxiliary[at + 2u] = sigmoid(value.z);
      classifier_auxiliary[at + 3u] = sigmoid(value.w);
    }
    workgroupBarrier();
    // Each thread computes the same four units for two neighboring parts, so
    // every weight load serves both. Each part keeps its arithmetic order.
    let first_slot = local.x / 16u * 2u;
    let first_part = batch * 8u + first_slot;
    let first_styled = styled_part(block, first_part);
    let second_styled = styled_part(block, first_part + 1u);
    for (var q = local.x % 16u; (first_styled || second_styled) && q < 44u; q += 16u) {
      var first = weights4[3780u + q];
      var second = first;
      let row = 260u + q * 80u;
      for (var feature_channel = 0u; feature_channel < 32u; feature_channel++) {
        let leaf_weight = weights4[row + feature_channel];
        let context_weight = weights4[row + 32u + feature_channel];
        let first_leaf = first_slot * 32u + feature_channel;
        let first_context = (31u + first_part) * 32u + feature_channel;
        first += leaf_weight * classifier_leaves[first_leaf] + context_weight * local_tree[first_context];
        second += leaf_weight * classifier_leaves[first_leaf + 32u] +
          context_weight * local_tree[first_context + 32u];
      }
      for (var a = 0u; a < 16u; a++) {
        let weight = weights4[row + 64u + a];
        first += weight * classifier_auxiliary[first_slot * 16u + a];
        second += weight * classifier_auxiliary[(first_slot + 1u) * 16u + a];
      }
      if (first_styled) { store_projected(first_slot * 176u + q * 4u, tanh(first)); }
      if (second_styled) { store_projected((first_slot + 1u) * 176u + q * 4u, tanh(second)); }
    }
    workgroupBarrier();
    for (var output = lane; styled && output < 9u; output += 8u) {
      var score = weights[50672u + output];
      for (var c = 0u; c < 176u; c++) {
        score += weights[16320u + c * 9u + output] *
          classifier_projected[slot * 176u + c];
      }
      classifier_scores[slot * 9u + output] = score;
    }
    workgroupBarrier();
    if (lane == 0u && token_valid) {
      var selected = 0u;
      // The class needs four bits of its label byte. The other four carry the
      // selected class's softmax probability in sixteenths, rounded down;
      // whitespace is never classified and reports the top level.
      var level = 15u;
      if (styled) {
        var selected_score = classifier_scores[slot * 9u];
        for (var output = 1u; output < 9u; output++) {
          let score = classifier_scores[slot * 9u + output];
          if (score > selected_score) { selected_score = score; selected = output; }
        }
        var total = 0.0;
        for (var output = 0u; output < 9u; output++) {
          total += exp(classifier_scores[slot * 9u + output] - selected_score);
        }
        level = min(15u, u32(16.0 / total));
      }
      let ignored = atomicOr(&labels[token / 4u], (selected | (level << 4u)) << ((token & 3u) * 8u));
    }
    workgroupBarrier();
  }
}

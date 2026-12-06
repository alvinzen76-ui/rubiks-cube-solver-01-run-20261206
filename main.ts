// Rubik's Cube solver — Kociemba two-phase with length optimisation.
// Written from scratch. Single self-contained file, no dependencies.
// Deterministic: all search cutoffs are node counts, never wall-clock.
//
// Input : $MAKEFUN_INPUT_DIR (default /input)  with <id>/cube.txt facelet strings
// Output: $MAKEFUN_OUTPUT_DIR (default /output) with <id>/solution.txt move lists

import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";

// ---------------------------------------------------------------------------
// Face / move basics. Faces: 0=U 1=R 2=F 3=D 4=L 5=B.
// A move is encoded m = face*3 + (exp-1), exp in {1,2,3} (quarter, half, ccw).
// ---------------------------------------------------------------------------
const FACE_NAME = ["U", "R", "F", "D", "L", "B"];
const EXP_SUFFIX = ["", "2", "'"];
const FACE_AXIS = [0, 1, 2, 0, 1, 2]; // U/D -> 0, R/L -> 1, F/B -> 2

function moveName(m) {
  return FACE_NAME[(m / 3) | 0] + EXP_SUFFIX[m % 3];
}
function moveFace(m) { return (m / 3) | 0; }

// ---------------------------------------------------------------------------
// Facelet geometry. Each of the 54 facelets gets a 3D position (on the cube
// surface) and an outward normal. Face grids follow the standard net:
//   U: rows B->F, cols L->R      D: rows F->B, cols L->R
//   R: rows U->D, cols F->B      L: rows U->D, cols B->F
//   F: rows U->D, cols L->R      B: rows U->D, cols R->L
// A clockwise quarter turn of a face (seen from outside) is a rotation of
// -90 degrees about the face's outward normal applied to its layer.
// ---------------------------------------------------------------------------
const NORMALS = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
];
const FACELET_POS = []; // [x,y,z] per facelet index
const FACELET_NRM = [];
for (let f = 0; f < 6; f++) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let p;
      if (f === 0) p = [c - 1, 1, r - 1];        // U
      else if (f === 1) p = [1, 1 - r, 1 - c];   // R
      else if (f === 2) p = [c - 1, 1 - r, 1];   // F
      else if (f === 3) p = [c - 1, -1, 1 - r];  // D
      else if (f === 4) p = [-1, 1 - r, c - 1];  // L
      else p = [1 - c, 1 - r, -1];               // B
      FACELET_POS.push(p);
      FACELET_NRM.push(NORMALS[f]);
    }
  }
}
function vecKey(p, n) {
  return ((p[0] + 1) * 9 + (p[1] + 1) * 3 + (p[2] + 1)) * 27 +
         ((n[0] + 1) * 9 + (n[1] + 1) * 3 + (n[2] + 1));
}
const FACELET_INDEX = new Map();
for (let i = 0; i < 54; i++) FACELET_INDEX.set(vecKey(FACELET_POS[i], FACELET_NRM[i]), i);

// Rotate vector v by -90 degrees about unit axis a:  v' = a(a.v) - a x v.
function rotMinus90(v, a) {
  const d = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
  return [
    a[0] * d - (a[1] * v[2] - a[2] * v[1]),
    a[1] * d - (a[2] * v[0] - a[0] * v[2]),
    a[2] * d - (a[0] * v[1] - a[1] * v[0]),
  ];
}
// Build a facelet permutation: perm[i] = index the facelet at i moves to,
// under the transform fn applied to (pos, normal) of every facelet.
function buildPerm(fn) {
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const [p, n] = fn(FACELET_POS[i], FACELET_NRM[i]);
    perm[i] = FACELET_INDEX.get(vecKey(p, n));
  }
  return perm;
}
function applyPerm(state, perm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = state[i];
  return out;
}
// Clockwise quarter-turn facelet perms for the 6 faces.
const FACE_PERM = [];
for (let f = 0; f < 6; f++) {
  const a = NORMALS[f];
  FACE_PERM.push(buildPerm((p, n) => {
    if (p[0] * a[0] + p[1] * a[1] + p[2] * a[2] !== 1) return [p, n];
    return [rotMinus90(p, a), rotMinus90(n, a)];
  }));
}
// Facelet perms for all 18 moves.
const MOVE_PERM = [];
for (let f = 0; f < 6; f++) {
  let cur = null;
  for (let e = 0; e < 3; e++) {
    cur = cur === null ? FACE_PERM[f] : composePerm(cur, FACE_PERM[f]);
    MOVE_PERM.push(cur);
  }
}
function composePerm(p, q) { // apply p, then q
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[i] = q[p[i]];
  return out;
}

// ---------------------------------------------------------------------------
// Cubie representation. Corners: 0=URF 1=UFL 2=ULB 3=UBR 4=DFR 5=DLF 6=DBL
// 7=DRB. Edges: 0=UR 1=UF 2=UL 3=UB 4=DR 5=DF 6=DL 7=DB 8=FR 9=FL 10=BL
// 11=BR. State arrays: cp/co (8), ep/eo (12). Position i holds cubie cp[i]
// with orientation co[i].
// ---------------------------------------------------------------------------
const CORNER_FACELETS = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const CORNER_COLORS = [
  [0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1],
  [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5],
];
const EDGE_FACELETS = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const EDGE_COLORS = [
  [0, 1], [0, 2], [0, 4], [0, 5], [3, 1], [3, 2],
  [3, 4], [3, 5], [2, 1], [2, 4], [5, 4], [5, 1],
];
const CORNER_BY_COLORSET = new Map();
CORNER_COLORS.forEach((cols, i) => {
  CORNER_BY_COLORSET.set([...cols].sort((a, b) => a - b).join(","), i);
});
const EDGE_BY_COLORSET = new Map();
EDGE_COLORS.forEach((cols, i) => {
  EDGE_BY_COLORSET.set([...cols].sort((a, b) => a - b).join(","), i);
});

function cubieFromFacelets(fl) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const idx = CORNER_FACELETS[i];
    const cols = [fl[idx[0]], fl[idx[1]], fl[idx[2]]];
    const cubie = CORNER_BY_COLORSET.get([...cols].sort((a, b) => a - b).join(","));
    cp[i] = cubie;
    // orientation: slot holding this cubie's U/D-coloured sticker
    const primary = CORNER_COLORS[cubie][0];
    co[i] = cols[0] === primary ? 0 : cols[1] === primary ? 1 : 2;
  }
  for (let i = 0; i < 12; i++) {
    const idx = EDGE_FACELETS[i];
    const cols = [fl[idx[0]], fl[idx[1]]];
    const cubie = EDGE_BY_COLORSET.get([...cols].sort((a, b) => a - b).join(","));
    ep[i] = cubie;
    eo[i] = cols[0] === EDGE_COLORS[cubie][0] ? 0 : 1;
  }
  return { cp, co, ep, eo };
}
function faceletsFromCubie(cu) {
  const fl = new Array(54).fill(0);
  for (let i = 0; i < 8; i++) {
    const cubie = cu.cp[i], ori = cu.co[i], idx = CORNER_FACELETS[i], cols = CORNER_COLORS[cubie];
    for (let k = 0; k < 3; k++) fl[idx[(k + ori) % 3]] = cols[k];
  }
  for (let i = 0; i < 12; i++) {
    const cubie = cu.ep[i], ori = cu.eo[i], idx = EDGE_FACELETS[i], cols = EDGE_COLORS[cubie];
    for (let k = 0; k < 2; k++) fl[idx[(k + ori) % 2]] = cols[k];
  }
  // centres never move
  for (let f = 0; f < 6; f++) fl[f * 9 + 4] = f;
  return fl;
}
function identityCubie() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: new Array(12).fill(0),
  };
}
// multiplyInto(out, a, b): out = a followed by b.
function multiplyInto(out, a, b) {
  for (let i = 0; i < 8; i++) {
    out.cp[i] = a.cp[b.cp[i]];
    out.co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    out.ep[i] = a.ep[b.ep[i]];
    out.eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
}
function cloneCubie(cu) {
  return { cp: [...cu.cp], co: [...cu.co], ep: [...cu.ep], eo: [...cu.eo] };
}
function invertCubie(cu) {
  const out = identityCubie();
  for (let i = 0; i < 8; i++) {
    out.cp[cu.cp[i]] = i;
    out.co[cu.cp[i]] = (3 - cu.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    out.ep[cu.ep[i]] = i;
    out.eo[cu.ep[i]] = cu.eo[i];
  }
  return out;
}

// Cubie move tables for the 18 moves, derived from the facelet perms.
const MOVE_CUBIE = [];
{
  const solved = [];
  for (let f = 0; f < 6; f++) for (let k = 0; k < 9; k++) solved.push(f);
  for (let m = 0; m < 18; m++) {
    MOVE_CUBIE.push(cubieFromFacelets(applyPerm(solved, MOVE_PERM[m])));
  }
}

// ---------------------------------------------------------------------------
// Coordinates.
// ---------------------------------------------------------------------------
function getTwist(cu) {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + cu.co[i];
  return t;
}
function setTwist(cu, t) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) { cu.co[i] = t % 3; sum += cu.co[i]; t = (t / 3) | 0; }
  cu.co[7] = (3 - (sum % 3)) % 3;
}
function getFlip(cu) {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + cu.eo[i];
  return f;
}
function setFlip(cu, f) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) { cu.eo[i] = f % 2; sum += cu.eo[i]; f = (f / 2) | 0; }
  cu.eo[11] = (2 - (sum % 2)) % 2;
}
const CNK = []; // binomials C[n][k], 0 if k > n
for (let n = 0; n <= 12; n++) {
  CNK.push([]);
  for (let k = 0; k <= 4; k++) {
    if (k > n) CNK[n].push(0);
    else if (k === 0) CNK[n].push(1);
    else { let v = 1; for (let j = 0; j < k; j++) v = (v * (n - j)) / (j + 1); CNK[n].push(v); }
  }
}
function isSliceEdge(e) { return e >= 8; }
function getSlice(cu) {
  let rank = 0, cnt = 0;
  for (let i = 0; i < 12; i++) {
    if (isSliceEdge(cu.ep[i])) { cnt++; rank += CNK[i][cnt]; }
  }
  return rank;
}
function setSlice(cu, rank) {
  // colex unranking of the 4 slice-edge positions
  const pos = [0, 0, 0, 0];
  let r = rank;
  for (let j = 3; j >= 0; j--) {
    let p = j;
    while (CNK[p + 1][j + 1] <= r) p++;
    pos[j] = p;
    r -= CNK[p][j + 1];
  }
  const inSlice = new Array(12).fill(false);
  for (const p of pos) inSlice[p] = true;
  let s = 8, o = 0;
  for (let i = 0; i < 12; i++) cu.ep[i] = inSlice[i] ? s++ : o++;
}
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function getPerm8(p) { // factorial index of permutation of 0..7 in array p[0..7]
  let idx = 0;
  for (let i = 0; i < 7; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 8; j++) if (p[j] < p[i]) cnt++;
    idx += cnt * FACT[7 - i];
  }
  return idx;
}
function setPerm8(p, idx) {
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) {
    const d = (idx / FACT[7 - i]) | 0;
    idx %= FACT[7 - i];
    p[i] = avail.splice(d, 1)[0];
  }
}
function getSlicePerm(cu) {
  let idx = 0;
  for (let i = 0; i < 3; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 4; j++) if (cu.ep[8 + j] < cu.ep[8 + i]) cnt++;
    idx += cnt * FACT[3 - i];
  }
  return idx;
}
function setSlicePerm(cu, idx) {
  const avail = [8, 9, 10, 11];
  for (let i = 0; i < 4; i++) {
    const d = (idx / FACT[3 - i]) | 0;
    idx %= FACT[3 - i];
    cu.ep[8 + i] = avail.splice(d, 1)[0];
  }
}

// ---------------------------------------------------------------------------
// Coordinate move tables (generated at startup).
// ---------------------------------------------------------------------------
const SLICE_GOAL = 494; // rank of positions {8,9,10,11}
const twistMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const sliceMove = new Uint16Array(495 * 18);
{
  const tmp = identityCubie(), out = identityCubie();
  for (let t = 0; t < 2187; t++) {
    const cu = identityCubie(); setTwist(cu, t);
    for (let m = 0; m < 18; m++) { multiplyInto(out, cu, MOVE_CUBIE[m]); twistMove[t * 18 + m] = getTwist(out); }
  }
  for (let f = 0; f < 2048; f++) {
    const cu = identityCubie(); setFlip(cu, f);
    for (let m = 0; m < 18; m++) { multiplyInto(out, cu, MOVE_CUBIE[m]); flipMove[f * 18 + m] = getFlip(out); }
  }
  for (let s = 0; s < 495; s++) {
    const cu = identityCubie(); setSlice(cu, s);
    for (let m = 0; m < 18; m++) { multiplyInto(out, cu, MOVE_CUBIE[m]); sliceMove[s * 18 + m] = getSlice(out); }
  }
  void tmp;
}
// Phase-2 moves: U,U2,U',D,D2,D',R2,F2,L2,B2 (indices into the 18 moves).
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const P2_FACE = P2_MOVES.map(moveFace);
const cornerMoveP2 = new Uint16Array(40320 * 10);
const edgeMoveP2 = new Uint16Array(40320 * 10);
const slicePermMove = new Uint8Array(24 * 10);
{
  const out = identityCubie();
  for (let c = 0; c < 40320; c++) {
    const cu = identityCubie(); setPerm8(cu.cp, c);
    for (let k = 0; k < 10; k++) { multiplyInto(out, cu, MOVE_CUBIE[P2_MOVES[k]]); cornerMoveP2[c * 10 + k] = getPerm8(out.cp); }
  }
  for (let e = 0; e < 40320; e++) {
    const cu = identityCubie(); setPerm8(cu.ep, e);
    for (let k = 0; k < 10; k++) { multiplyInto(out, cu, MOVE_CUBIE[P2_MOVES[k]]); edgeMoveP2[e * 10 + k] = getPerm8(out.ep.slice(0, 8)); }
  }
  for (let s = 0; s < 24; s++) {
    const cu = identityCubie(); setSlicePerm(cu, s);
    for (let k = 0; k < 10; k++) { multiplyInto(out, cu, MOVE_CUBIE[P2_MOVES[k]]); slicePermMove[s * 10 + k] = getSlicePerm(out); }
  }
}

// ---------------------------------------------------------------------------
// Pruning tables via BFS (generated at startup).
// ---------------------------------------------------------------------------
function bfsPrune(size, goal, expand) {
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[goal] = 0; queue[tail++] = goal;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    tail = expand(cur, d, dist, queue, tail);
  }
  return dist;
}
const pruneSliceFlip = bfsPrune(495 * 2048, SLICE_GOAL * 2048, (idx, d, dist, q, tail) => {
  const s = (idx / 2048) | 0, f = idx % 2048, sb = s * 18, fb = f * 18;
  for (let m = 0; m < 18; m++) {
    const nb = sliceMove[sb + m] * 2048 + flipMove[fb + m];
    if (dist[nb] === 255) { dist[nb] = d; q[tail++] = nb; }
  }
  return tail;
});
const pruneSliceTwist = bfsPrune(495 * 2187, SLICE_GOAL * 2187, (idx, d, dist, q, tail) => {
  const s = (idx / 2187) | 0, t = idx % 2187, sb = s * 18, tb = t * 18;
  for (let m = 0; m < 18; m++) {
    const nb = sliceMove[sb + m] * 2187 + twistMove[tb + m];
    if (dist[nb] === 255) { dist[nb] = d; q[tail++] = nb; }
  }
  return tail;
});
const pruneTwistFlip = bfsPrune(2187 * 2048, 0, (idx, d, dist, q, tail) => {
  const t = (idx / 2048) | 0, f = idx % 2048, tb = t * 18, fb = f * 18;
  for (let m = 0; m < 18; m++) {
    const nb = twistMove[tb + m] * 2048 + flipMove[fb + m];
    if (dist[nb] === 255) { dist[nb] = d; q[tail++] = nb; }
  }
  return tail;
});
const pruneCornerSlice = bfsPrune(40320 * 24, 0, (idx, d, dist, q, tail) => {
  const c = (idx / 24) | 0, s = idx % 24, cb = c * 10, sb = s * 10;
  for (let k = 0; k < 10; k++) {
    const nb = cornerMoveP2[cb + k] * 24 + slicePermMove[sb + k];
    if (dist[nb] === 255) { dist[nb] = d; q[tail++] = nb; }
  }
  return tail;
});
const pruneEdgeSlice = bfsPrune(40320 * 24, 0, (idx, d, dist, q, tail) => {
  const e = (idx / 24) | 0, s = idx % 24, eb = e * 10, sb = s * 10;
  for (let k = 0; k < 10; k++) {
    const nb = edgeMoveP2[eb + k] * 24 + slicePermMove[sb + k];
    if (dist[nb] === 255) { dist[nb] = d; q[tail++] = nb; }
  }
  return tail;
});

function phase1Heuristic(twist, flip, slice) {
  const a = pruneSliceFlip[slice * 2048 + flip];
  const b = pruneSliceTwist[slice * 2187 + twist];
  const c = pruneTwistFlip[twist * 2048 + flip];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}
function phase2Heuristic(cperm, eperm, sperm) {
  const a = pruneCornerSlice[cperm * 24 + sperm];
  const b = pruneEdgeSlice[eperm * 24 + sperm];
  return a > b ? a : b;
}

// ---------------------------------------------------------------------------
// Exact phase-2 distance table for all H-subgroup states within depth 8 of
// solved, built by BFS at startup and stored in an open-addressing hash
// table (key -> exact distance). States not in the table have distance >= 9.
// ---------------------------------------------------------------------------
const P2T_DEPTH = 8;
const P2T_CAP = 1 << 23; // 8.39M slots for ~5.07M entries
const P2T_MASK = P2T_CAP - 1;
const p2tKeys = new Float64Array(P2T_CAP).fill(-1);
const p2tDist = new Uint8Array(P2T_CAP);
function p2tSlot(key) {
  const lo = key % 4294967296;
  const hi = (key - lo) / 4294967296;
  let h = (Math.imul(lo, 2654435761) ^ Math.imul(hi + 1, 2246822519)) >>> 0;
  return h & P2T_MASK;
}
function p2tLookup(key) {
  let slot = p2tSlot(key);
  while (true) {
    const k = p2tKeys[slot];
    if (k === -1) return -1;
    if (k === key) return p2tDist[slot];
    slot = (slot + 1) & P2T_MASK;
  }
}
function p2tInsert(key, dist) {
  let slot = p2tSlot(key);
  while (p2tKeys[slot] !== -1) {
    if (p2tKeys[slot] === key) return false;
    slot = (slot + 1) & P2T_MASK;
  }
  p2tKeys[slot] = key; p2tDist[slot] = dist;
  return true;
}
function p2Key(cperm, eperm, sperm) { return (cperm * 40320 + eperm) * 24 + sperm; }
{
  // BFS level by level from the solved state.
  let level = new Float64Array(6000000);
  let next = new Float64Array(6000000);
  let levelCount = 1;
  level[0] = 0;
  p2tInsert(0, 0);
  for (let d = 1; d <= P2T_DEPTH; d++) {
    let nextCount = 0;
    for (let i = 0; i < levelCount; i++) {
      const key = level[i];
      const sperm = key % 24;
      const rest = (key - sperm) / 24;
      const eperm = rest % 40320;
      const cperm = (rest - eperm) / 40320;
      const cb = cperm * 10, eb = eperm * 10, sb = sperm * 10;
      for (let k = 0; k < 10; k++) {
        const nk = p2Key(cornerMoveP2[cb + k], edgeMoveP2[eb + k], slicePermMove[sb + k]);
        if (p2tInsert(nk, d)) next[nextCount++] = nk;
      }
    }
    const swap = level; level = next; next = swap;
    levelCount = nextCount;
  }
}

// ---------------------------------------------------------------------------
// Search. A shared deterministic node budget; exceeding it throws ABORT.
// ---------------------------------------------------------------------------
const ABORT = { tag: "budget-abort" };
let nodeBudget = { used: 0, cap: 0 };
function charge() {
  if (++nodeBudget.used > nodeBudget.cap) throw ABORT;
}

// Phase-2 IDA*: find a shortest phase-2 solution of length <= limit for
// the given phase-2 coordinates. Returns array of 18-move indices, or null.
// A per-call node sub-budget (subCap) keeps a single hard leaf from eating
// the whole search budget: exceeding it aborts just this call (P2ABORT).
const P2ABORT = { tag: "p2-budget-abort" };
let p2Used = 0, p2Cap = 0;
// Greedy descent through the exact table: from a state with exact distance
// td, repeatedly take the first move (fixed order) that lowers the exact
// distance by one. Fills path starting at depth; returns depth + td.
function p2Descent(cperm, eperm, sperm, td, path, depth) {
  let cp = cperm, ep = eperm, sp = sperm, d = td;
  for (let step = 0; step < td; step++) {
    for (let k = 0; k < 10; k++) {
      const ncp = cornerMoveP2[cp * 10 + k], nep = edgeMoveP2[ep * 10 + k], nsp = slicePermMove[sp * 10 + k];
      if (p2tLookup(p2Key(ncp, nep, nsp)) === d - 1) {
        path[depth + step] = P2_MOVES[k];
        cp = ncp; ep = nep; sp = nsp; d--;
        break;
      }
    }
  }
  return depth + td;
}
function phase2Solve(cperm, eperm, sperm, limit, subCap) {
  const path = new Int32Array(32);
  p2Used = 0; p2Cap = subCap;
  const td = p2tLookup(p2Key(cperm, eperm, sperm));
  if (td >= 0) {
    if (td > limit) return null;
    const len = p2Descent(cperm, eperm, sperm, td, path, 0);
    return Array.from(path.slice(0, len));
  }
  let h0 = phase2Heuristic(cperm, eperm, sperm);
  if (h0 < P2T_DEPTH + 1) h0 = P2T_DEPTH + 1; // not in table => dist >= 9
  try {
    for (let depth = h0; depth <= limit; depth++) {
      const len = p2dfs(cperm, eperm, sperm, depth, -1, path, 0);
      if (len >= 0) return Array.from(path.slice(0, len));
    }
  } catch (e) {
    if (e !== P2ABORT) throw e;
  }
  return null;
}
// Returns the total solution length found (<= target), or -1.
function p2dfs(cperm, eperm, sperm, target, prevFace, path, depth) {
  charge();
  if (++p2Used > p2Cap) throw P2ABORT;
  if (cperm === 0 && eperm === 0 && sperm === 0) return depth;
  const td = p2tLookup(p2Key(cperm, eperm, sperm));
  if (td >= 0) {
    if (depth + td > target) return -1;
    return p2Descent(cperm, eperm, sperm, td, path, depth);
  }
  let h = phase2Heuristic(cperm, eperm, sperm);
  if (h < P2T_DEPTH + 1) h = P2T_DEPTH + 1;
  if (depth + h > target) return -1;
  const remaining = target - depth;
  void remaining;
  for (let k = 0; k < 10; k++) {
    const f = P2_FACE[k];
    if (f === prevFace) continue;
    if (prevFace >= 0 && FACE_AXIS[f] === FACE_AXIS[prevFace] && f < prevFace) continue;
    path[depth] = P2_MOVES[k];
    const len = p2dfs(cornerMoveP2[cperm * 10 + k], edgeMoveP2[eperm * 10 + k], slicePermMove[sperm * 10 + k], target, f, path, depth + 1);
    if (len >= 0) return len;
  }
  return -1;
}

// Phase-1 DFS: enumerate phase-1 solutions of exact length d1 for the cube
// (given by its phase-1 coordinates and full cubie state). At each leaf the
// callback receives the move path; returning true stops the search.
function phase1Enumerate(cubie, twist, flip, slice, d1, onLeaf) {
  const path = new Int32Array(32);
  return p1dfs(cubie, twist, flip, slice, 0, d1, -1, path, onLeaf);
}
function p1dfs(cubie, twist, flip, slice, depth, d1, prevFace, path, onLeaf) {
  charge();
  if (depth === d1) {
    if (twist === 0 && flip === 0 && slice === SLICE_GOAL) return onLeaf(path, d1);
    return false;
  }
  const h = phase1Heuristic(twist, flip, slice);
  if (depth + h > d1) return false;
  for (let m = 0; m < 18; m++) {
    const f = moveFace(m);
    if (f === prevFace) continue;
    if (prevFace >= 0 && FACE_AXIS[f] === FACE_AXIS[prevFace] && f < prevFace) continue;
    path[depth] = m;
    if (p1dfs(cubie, twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depth + 1, d1, f, path, onLeaf)) return true;
  }
  return false;
}

// Replay a move path on a cubie state into a caller-provided output cubie
// (uses one internal scratch cubie; no allocation).
const _replayScratch = identityCubie();
function replayPathInto(out, cubie, path, len) {
  let cur = cubie, nxt = _replayScratch, dst = out;
  for (let i = 0; i < len; i++) {
    multiplyInto(nxt, cur, MOVE_CUBIE[path[i]]);
    cur = nxt; nxt = (nxt === _replayScratch) ? dst : _replayScratch;
  }
  if (cur !== dst) {
    // copy cur into out
    for (let i = 0; i < 8; i++) { out.cp[i] = cur.cp[i]; out.co[i] = cur.co[i]; }
    for (let i = 0; i < 12; i++) { out.ep[i] = cur.ep[i]; out.eo[i] = cur.eo[i]; }
  }
  return out;
}
const _leafCubie = identityCubie();
function replayPath(cubie, path, len) {
  return replayPathInto(_leafCubie, cubie, path, len);
}

// Solve a cubie state with total length <= T (two-phase decomposition).
// Returns array of 18-move indices or null.
let lastSearchNodes = 0;
function solveForTotal(cubie, T, cap) {
  const twist = getTwist(cubie), flip = getFlip(cubie), slice = getSlice(cubie);
  const h1 = phase1Heuristic(twist, flip, slice);
  let result = null;
  let remaining = cap;
  lastSearchNodes = 0;
  // Each phase-1 depth gets its own sub-budget so one deep level cannot
  // starve the others.
  const perD1Cap = Math.max(250000, Math.min(2500000, (cap / 4) | 0));
  for (let d1 = h1; d1 <= Math.min(T, 14) && !result && remaining > 0; d1++) {
    nodeBudget = { used: 0, cap: Math.min(perD1Cap, remaining) };
    try {
      phase1Enumerate(cubie, twist, flip, slice, d1, (path, len) => {
        const after = replayPath(cubie, path, len);
        const cp = getPerm8(after.cp), ep = getPerm8(after.ep.slice(0, 8)), sp = getSlicePerm(after);
        // Lower bound on this leaf's phase-2 length (exact when tabulated).
        const td = p2tLookup(p2Key(cp, ep, sp));
        const lb = td >= 0 ? td : Math.max(phase2Heuristic(cp, ep, sp), P2T_DEPTH + 1);
        if (len + lb > T) return false;
        const p2 = phase2Solve(cp, ep, sp, T - len, 40000);
        if (p2) {
          result = [...Array.from(path.slice(0, len)), ...p2];
          return true;
        }
        return false;
      });
    } catch (e) {
      if (e !== ABORT) throw e;
      // sub-budget for this depth exhausted: move on to the next depth
    }
    remaining -= nodeBudget.used;
    lastSearchNodes += nodeBudget.used;
  }
  return result;
}

// Classic quick two-phase: shortest phase-1 to first G1 leaf, then optimal
// phase-2 for that leaf. Returns moves or null.
function firstSolution(cubie, cap) {
  nodeBudget = { used: 0, cap };
  const twist = getTwist(cubie), flip = getFlip(cubie), slice = getSlice(cubie);
  const h1 = phase1Heuristic(twist, flip, slice);
  for (let d1 = h1; d1 <= 13; d1++) {
    let result = null;
    try {
      phase1Enumerate(cubie, twist, flip, slice, d1, (path, len) => {
        const after = replayPath(cubie, path, len);
        const cp = getPerm8(after.cp), ep = getPerm8(after.ep.slice(0, 8)), sp = getSlicePerm(after);
        const p2 = phase2Solve(cp, ep, sp, 20, 200000);
        if (p2) { result = [...Array.from(path.slice(0, len)), ...p2]; return true; }
        return false;
      });
    } catch (e) {
      if (e !== ABORT) throw e;
      return null;
    }
    if (result) return result;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Move-sequence post-processing: merge adjacent same-face moves (including
// across a commuting opposite-face move). Moves are 18-move indices.
// ---------------------------------------------------------------------------
function simplify(moves) {
  const mv = moves.map((m) => [moveFace(m), (m % 3) + 1]); // [face, exp]
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i + 1 < mv.length; i++) {
      if (mv[i][0] === mv[i + 1][0]) {
        const e = (mv[i][1] + mv[i + 1][1]) % 4;
        if (e === 0) mv.splice(i, 2);
        else { mv[i][1] = e; mv.splice(i + 1, 1); }
        changed = true; break;
      }
      if (i + 2 < mv.length && mv[i][0] === mv[i + 2][0] &&
          FACE_AXIS[mv[i + 1][0]] === FACE_AXIS[mv[i][0]] && mv[i + 1][0] !== mv[i][0]) {
        // middle move is on the opposite face of the same axis: it commutes
        const t = mv[i + 1]; mv[i + 1] = mv[i + 2]; mv[i + 2] = t;
        changed = true; break;
      }
    }
  }
  return mv.map(([f, e]) => f * 3 + (e - 1));
}
// Inverse of a move list: reverse order, exponent e -> (4-e)%4 (never 0).
function invertMoveList(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const f = moveFace(moves[i]), e = (moves[i] % 3) + 1;
    const ei = (4 - e) % 4;
    out.push(f * 3 + ei - 1);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Whole-cube rotations for the three UD-axis choices. A rotation R applied
// to the state; solution moves map back via the face whose normal is
// R^-1(normal of the move's face).
// ---------------------------------------------------------------------------
function rotVecX90(v) { return [v[0], -v[2], v[1]]; }   // +90 deg about +x
function rotVecZ90(v) { return [-v[1], v[0], v[2]]; }   // +90 deg about +z
function rotVecX_90(v) { return [v[0], v[2], -v[1]]; }
function rotVecZ_90(v) { return [v[1], -v[0], v[2]]; }
const ROTATIONS = [
  { apply: null, inv: null },
  { apply: rotVecX90, inv: rotVecX_90 },
  { apply: rotVecZ90, inv: rotVecZ_90 },
];
function rotateFacelets(fl, rotFn) {
  const perm = buildPerm((p, n) => [rotFn(p), rotFn(n)]);
  return applyPerm(fl, perm);
}
// After rotating/mirroring the whole cube, the centre stickers have moved
// too. Relabel every facelet's colour by the same transform (colour of face
// f becomes the face whose normal is fn(normal of f)) so the state is again
// expressed in the standard centre frame.
function relabelFacelets(fl, fn) {
  const map = new Array(6);
  for (let f = 0; f < 6; f++) {
    const t = fn(NORMALS[f]);
    for (let g = 0; g < 6; g++) {
      if (NORMALS[g][0] === t[0] && NORMALS[g][1] === t[1] && NORMALS[g][2] === t[2]) map[f] = g;
    }
  }
  return fl.map((l) => map[l]);
}
function transformState(fl, fn) {
  return relabelFacelets(rotateFacelets(fl, fn), fn);
}
function faceMapBack(rot) {
  // returns map: face in rotated frame -> face in original frame
  const map = new Array(6);
  for (let f = 0; f < 6; f++) {
    const target = rot.inv(NORMALS[f]);
    for (let g = 0; g < 6; g++) {
      if (NORMALS[g][0] === target[0] && NORMALS[g][1] === target[1] && NORMALS[g][2] === target[2]) map[f] = g;
    }
  }
  return map;
}

// ---------------------------------------------------------------------------
// Per-cube solving with variants (3 UD-axis choices x {normal, inverse}).
// ---------------------------------------------------------------------------
const FIRST_CAP = 600000;       // nodes per variant for the quick solution
const OPT_BUDGET_PER_CUBE = 26000000; // total T-loop optimisation nodes per cube


function solveCube(cubie, facelets) {
  // Build variants: {state, mapBack(moves)->moves in original frame}.
  // 3 axes x {normal, inverse} = 6 decompositions.
  const variants = [];
  for (let r = 0; r < 3; r++) {
    const rot = ROTATIONS[r];
    let vCubie = cubie, vFacelets = facelets;
    if (rot.apply) {
      vFacelets = transformState(facelets, rot.apply);
      vCubie = cubieFromFacelets(vFacelets);
    }
    const backMap = rot.apply ? faceMapBack(rot) : null;
    const mapRot = (moves) => backMap
      ? moves.map((m) => backMap[moveFace(m)] * 3 + (m % 3))
      : moves;
    variants.push({ state: vCubie, map: (mv) => mapRot(mv), firstLen: 999 });
    const inv = invertCubie(vCubie);
    variants.push({ state: inv, map: (mv) => mapRot(invertMoveList(mv)), firstLen: 999 });
  }
  // Quick solutions first.
  let best = null;
  for (const v of variants) {
    const sol = firstSolution(v.state, FIRST_CAP);
    if (sol) {
      const mapped = simplify(v.map(sol));
      v.firstLen = mapped.length;
      if (!best || mapped.length < best.length) best = mapped;
    }
  }
  if (!best) {
    // Last-resort: generous bounded search on the plain variant.
    const sol = solveForTotal(variants[0].state, 24, 8000000);
    if (sol) best = simplify(variants[0].map(sol));
  }
  if (!best) return null;
  // Optimisation: try to beat the current best length, target descending,
  // variants in order of their quick-solution length. Attempts run in two
  // budget rounds (small cap for every variant first, then larger caps) so
  // a cheap find on any variant is never starved by an expensive dead end
  // on another.
  variants.sort((a, b) => (a.firstLen - b.firstLen) || 0);
  let budgetLeft = OPT_BUDGET_PER_CUBE;
  let T = best.length - 1;
  while (T >= 13 && budgetLeft > 0) {
    let found = null;
    for (const capRound of [1200000, 5000000]) {
      for (const v of variants) {
        if (budgetLeft <= 0) break;
        const sol = solveForTotal(v.state, T, Math.min(capRound, budgetLeft));
        budgetLeft -= lastSearchNodes;
        if (sol) {
          const mapped = simplify(v.map(sol));
          if (mapped.length < best.length) { found = mapped; break; }
        }
      }
      if (found) break;
    }
    if (found) { best = found; T = best.length - 1; }
    else T -= 1;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Verification helper: apply moves to facelets, check solved.
// ---------------------------------------------------------------------------
function isSolvedAfter(facelets, moves) {
  let cur = facelets;
  for (const m of moves) cur = applyPerm(cur, MOVE_PERM[m]);
  for (let f = 0; f < 6; f++) {
    for (let k = 0; k < 9; k++) if (cur[f * 9 + k] !== f) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------
function parseFacelets(text) {
  const s = text.trim();
  const faceIndex = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[i] = faceIndex[s[i]];
  return out;
}
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  for (const id of ids) {
    const cubePath = join(inputDir, id, "cube.txt");
    if (!existsSync(cubePath)) continue;
    const facelets = parseFacelets(readFileSync(cubePath, "utf8"));
    const cubie = cubieFromFacelets(facelets);
    let sol = solveCube(cubie, facelets);
    if (!sol || !isSolvedAfter(facelets, sol)) {
      // Fall back to the unsimplified best effort from a plain search.
      const raw = firstSolution(cubie, 4000000) ?? solveForTotal(cubie, 24, 8000000);
      if (raw && isSolvedAfter(facelets, raw)) sol = raw;
    }
    const text = sol ? sol.map(moveName).join(" ") + "\n" : "\n";
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), text, "utf8");
  }
}
main();

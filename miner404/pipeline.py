from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, Unpack, cast

import numpy as np
from PIL import Image
from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError
try:
    import httpx as _td_httpx
    _TD_TRANSPORT: tuple[type[BaseException], ...] = (_td_httpx.TransportError, ConnectionError, TimeoutError)
except ImportError:
    _TD_TRANSPORT = (ConnectionError, TimeoutError)

from . import critic, geocost, lineedit, measure_own, photo, prompts, sight, texcost
from .budget import CALL_LIMIT, CREDIT_LIMIT, PRICING, Budget, exact_case
from .codefix import fix_module
from .fallback import fallback_module
from .images import data_url, object_closeup, object_square, photo_background, png_data_url, side_by_side, to_jpeg, zoomed_views
from .patch import apply as patched
from .powfix import fix_unary_pow
from .stretch import stretches_by_edits, stretches_whole_object

SOL, ASTRA63 = "gpt-6.2-sol", "gpt-6.3-astra"
DRAFT_ID, REDRAFT_ID, TEXT_CHECK_ID, TEXT_READ_ID, FACE_ON_ID, SPEED_REPAIR_ID, STRETCH_ID = 1, 50, 9984, 9985, 9960, 9770, 9790
EDIT_ID, REPAIR_OFFSET, CRITIC_ID, ROUND_ID, DUEL_ID = 100, 5000, 9500, 1600, 9600
DRAFT_MOST, EDIT_MOST, EDIT_LEAST, REDRAFT_MOST, REPAIR_MOST, SPEED_MOST = 32000, 22000, 6000, 32768, 32768, 20000
MOST_ROUNDS, ROUND_EFFORT, ROUND_LEAST, ROUND_MOST, MOST_MENDS = 5, "medium", 4000, 14000, 8
ROUND_ASKS, VOTES_KEPT, ROUND_CALLS, KEPT, EYE_TRIES = 85_000, 50_000, 6, 0.012, 2
WALL_CAP, FILL, MOST_RENDERS, ROUND_RENDERS = 46000, 0.999, 74, 12
JOIN_ATTEMPTS, TD_WAITS = 6, (5, 10, 20)
RENDER_WAITS, RENDER_WAITS_LATER = (5, 10, 20, 40, 60, 60), (5, 10)
RENDER_TIMEOUT_RETRIES, RENDER_THROTTLE_RETRIES, RENDER_LOST_RETRIES, RRA_GIVE_UPS = 2, 60, 3, 4
RENDER_GATEWAY_WAITS, GATEWAY_CODES = (5, 10, 15, 20), (500, 502, 504)
VERTEX_LIMIT, VERTEX_GOAL = 250000, 240000
SPEED_HINTS = 4
FO_FLAT, FO_PHOTO = 0.21, 0.6
REFUSED = (400, 403, 404, 413, 422)

LEVEL_VIEW = RenderOptions(thetas=(0,), phis=(0,), img_size=384, gap=0, bg_color="ffffff", lighting="neutral")
FRONT_JUDGE = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff", lighting="neutral")
GRID_VIEW = RenderOptions(lighting="neutral")

WRAPPER = """
function __drawCalls404(root) {
  let count = 0;
  root.traverse(function (node) { if (node.isMesh || node.isLine || node.isPoints) count += 1; });
  return count;
}

function __mergeByMaterial404(THREE, root) {
  root.updateMatrixWorld(true);
  const byMaterial = new Map();
  const groups = [];
  root.traverse(function (node) {
    if (!node.isMesh || node.isInstancedMesh || !node.visible || node.children.length || Array.isArray(node.material)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes.position) return;
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const names = Object.keys(geometry.attributes).sort();
    const key = names.map(function (n) { return n + ':' + geometry.attributes[n].itemSize; }).join(',');
    if (!byMaterial.has(node.material)) byMaterial.set(node.material, new Map());
    const byLayout = byMaterial.get(node.material);
    if (!byLayout.has(key)) { const group = { names: names, meshes: [] }; byLayout.set(key, group); groups.push(group); }
    byLayout.get(key).meshes.push(node);
  });
  const vector = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  const merged = [];
  for (const group of groups) {
    const meshes = group.meshes;
    if (meshes.length < 2) continue;
    let vertexCount = 0;
    let indexCount = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      vertexCount += geometry.attributes.position.count;
      indexCount += geometry.index ? geometry.index.count : geometry.attributes.position.count;
    }
    const arrays = {};
    for (const name of group.names) arrays[name] = new Float32Array(vertexCount * meshes[0].geometry.attributes[name].itemSize);
    const index = vertexCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
    let vertexOffset = 0;
    let indexOffset = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      const matrix = mesh.matrixWorld;
      normalMatrix.getNormalMatrix(matrix);
      const count = geometry.attributes.position.count;
      for (const name of group.names) {
        const attribute = geometry.attributes[name];
        const size = attribute.itemSize;
        const out = arrays[name];
        for (let i = 0; i < count; i++) {
          const base = (vertexOffset + i) * size;
          if (name === 'position' || name === 'normal') {
            vector.fromBufferAttribute(attribute, i);
            if (name === 'position') vector.applyMatrix4(matrix); else vector.applyNormalMatrix(normalMatrix);
            out[base] = vector.x; out[base + 1] = vector.y; out[base + 2] = vector.z;
          } else {
            out[base] = attribute.getX(i);
            if (size > 1) out[base + 1] = attribute.getY(i);
            if (size > 2) out[base + 2] = attribute.getZ(i);
            if (size > 3) out[base + 3] = attribute.getW(i);
          }
        }
      }
      const flip = matrix.determinant() < 0;
      const triangles = geometry.index ? geometry.index.count : count;
      for (let i = 0; i < triangles; i++) {
        const source = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i;
        index[indexOffset + i] = (geometry.index ? geometry.index.getX(source) : source) + vertexOffset;
      }
      vertexOffset += count;
      indexOffset += triangles;
    }
    const combined = new THREE.BufferGeometry();
    for (const name of group.names) {
      combined.setAttribute(name, new THREE.BufferAttribute(arrays[name], meshes[0].geometry.attributes[name].itemSize));
    }
    combined.setIndex(new THREE.BufferAttribute(index, 1));
    for (const mesh of meshes) mesh.parent.remove(mesh);
    merged.push(new THREE.Mesh(combined, meshes[0].material));
  }
  for (const mesh of merged) root.add(mesh);
}

function __vertices404(root) {
  let count = 0;
  root.traverse(function (node) {
    if ((node.isMesh || node.isLine || node.isPoints) && node.geometry && node.geometry.attributes && node.geometry.attributes.position) {
      count += node.geometry.attributes.position.count;
    }
  });
  return count;
}

function __like404(array, size) {
  return array instanceof Float32Array ? new Float32Array(size)
    : array instanceof Uint16Array ? new Uint16Array(size)
    : array instanceof Uint32Array ? new Uint32Array(size)
    : array instanceof Uint8Array ? new Uint8Array(size)
    : array instanceof Int8Array ? new Int8Array(size)
    : array instanceof Int16Array ? new Int16Array(size)
    : array instanceof Int32Array ? new Int32Array(size)
    : array instanceof Uint8ClampedArray ? new Uint8ClampedArray(size)
    : array instanceof Float64Array ? new Float64Array(size) : null;
}

function __weld404(THREE, root) {
  const bits = new Float32Array(1);
  const word = new Uint32Array(bits.buffer);
  const done = new Set();
  root.traverse(function (node) {
    if (!(node.isMesh || node.isLine || node.isPoints)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes || !geometry.attributes.position || done.has(geometry)) return;
    done.add(geometry);
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const count = geometry.attributes.position.count;
    const parts = [];
    for (const name of Object.keys(geometry.attributes)) {
      const attribute = geometry.attributes[name];
      const shared = attribute.isInterleavedBufferAttribute ? attribute.data : null;
      const array = shared ? shared.array : attribute.array;
      const size = attribute.itemSize;
      if (attribute.count !== count || !__like404(array, 0) || !(size >= 1)) return;
      parts.push({ name: name, attribute: attribute, array: array, size: size,
        stride: shared ? shared.stride : size, offset: shared ? attribute.offset : 0 });
    }
    const old = geometry.index ? geometry.index.array : null;
    const length = old ? geometry.index.count : count;
    if (old) for (let j = 0; j < length; j++) if (!(old[j] < count)) return;
    let capacity = 16;
    while (capacity < count * 2) capacity *= 2;
    const mask = capacity - 1;
    const table = new Int32Array(capacity).fill(-1);
    const keep = new Uint32Array(count);
    const remap = new Uint32Array(count);
    let unique = 0;
    for (let i = 0; i < count; i++) {
      let h = 0x2545f491;
      for (const part of parts) {
        const base = i * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) {
          bits[0] = part.array[base + k] + 0;
          h = Math.imul(h ^ word[0], 0x9e3779b1);
          h ^= h >>> 15;
        }
      }
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h ^= h >>> 13;
      let slot = h & mask;
      for (;;) {
        const found = table[slot];
        if (found < 0) {
          table[slot] = unique;
          keep[unique] = i;
          remap[i] = unique;
          unique += 1;
          break;
        }
        const first = keep[found];
        let same = true;
        for (const part of parts) {
          const a = first * part.stride + part.offset;
          const b = i * part.stride + part.offset;
          for (let k = 0; k < part.size && same; k++) same = part.array[a + k] === part.array[b + k];
          if (!same) break;
        }
        if (same) { remap[i] = found; break; }
        slot = (slot + 1) & mask;
      }
    }
    if (unique === count) return;
    for (const part of parts) {
      const out = __like404(part.array, unique * part.size);
      for (let j = 0; j < unique; j++) {
        const from = keep[j] * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) out[j * part.size + k] = part.array[from + k];
      }
      geometry.setAttribute(part.name, new THREE.BufferAttribute(out, part.size, part.attribute.normalized));
    }
    const index = unique > 65535 ? new Uint32Array(length) : new Uint16Array(length);
    for (let j = 0; j < length; j++) index[j] = remap[old ? old[j] : j];
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
  });
}

function __textures404(root) {
  const found = new Map();
  root.traverse(function (node) {
    const materials = node.material ? [].concat(node.material) : [];
    for (const material of materials) {
      for (const key of Object.keys(material)) {
        const value = material[key];
        if (value && value.isDataTexture && value.image && value.image.data) {
          if (!found.has(value)) found.set(value, []);
          found.get(value).push([material, key]);
        }
      }
    }
  });
  return found;
}

function __shrinkTextures404(THREE, root, limit) {
  for (let pass = 0; pass < 8; pass++) {
    const found = __textures404(root);
    let total = 0;
    let largest = null;
    for (const texture of found.keys()) {
      total += texture.image.data.byteLength;
      if (!largest || texture.image.data.byteLength > largest.image.data.byteLength) largest = texture;
    }
    if (total <= limit || !largest || largest.image.width < 16 || largest.image.height < 16) return;
    const width = largest.image.width;
    const height = largest.image.height;
    const data = largest.image.data;
    const channels = Math.round(data.length / (width * height));
    const halfWidth = Math.floor(width / 2);
    const halfHeight = Math.floor(height / 2);
    const size = halfWidth * halfHeight * channels;
    const out = data instanceof Float32Array ? new Float32Array(size)
      : data instanceof Uint16Array ? new Uint16Array(size) : new Uint8Array(size);
    for (let y = 0; y < halfHeight; y++) {
      for (let x = 0; x < halfWidth; x++) {
        for (let c = 0; c < channels; c++) {
          const a = ((2 * y) * width + 2 * x) * channels + c;
          const b = a + channels;
          const d = a + width * channels;
          out[(y * halfWidth + x) * channels + c] = (data[a] + data[b] + data[d] + data[d + channels]) / 4;
        }
      }
    }
    const smaller = new THREE.DataTexture(out, halfWidth, halfHeight, largest.format, largest.type);
    smaller.wrapS = largest.wrapS;
    smaller.wrapT = largest.wrapT;
    smaller.magFilter = largest.magFilter;
    smaller.minFilter = largest.minFilter;
    smaller.generateMipmaps = largest.generateMipmaps;
    smaller.colorSpace = largest.colorSpace;
    smaller.flipY = largest.flipY;
    smaller.repeat.copy(largest.repeat);
    smaller.offset.copy(largest.offset);
    smaller.needsUpdate = true;
    for (const [material, key] of found.get(largest)) material[key] = smaller;
  }
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__asset404(THREE));
  if (__drawCalls404(root) > 200) __mergeByMaterial404(THREE, root);
  if (__vertices404(root) > 250000) __weld404(THREE, root);
  __shrinkTextures404(THREE, root, 4100000);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = 0.95 / extent;
    root.scale.setScalar(scale);
    root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return root;
}
"""
_FIT = "  const box = new THREE.Box3().setFromObject(root);\n"
_TILT = """  const __low = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3());
  if (__low.y < 0.5 * Math.max(__low.x, __low.z) && Math.min(__low.x, __low.z) >= 0.25 * Math.max(__low.x, __low.z)) root.rotation.x = 15 * Math.PI / 180;
  if (root.rotation.x > 0 && __low.y < 0.2 * Math.max(__low.x, __low.z)) root.rotation.x = Math.max(root.rotation.x, 30 * Math.PI / 180);
"""


_EXPORT_LINE = "export default function generate(THREE) {\n"
_FINITE_FUNCTION = """
function __finite404(root) {
  const empty = [];
  root.traverse(function (node) {
    const at = node.isMesh && node.geometry && node.geometry.attributes.position;
    if (!at) return;
    const good = function (i) { return Number.isFinite(at.getX(i) + at.getY(i) + at.getZ(i)); };
    let first = -1, bad = 0;
    for (let i = 0; i < at.count; i++) { if (!good(i)) bad++; else if (first < 0) first = i; }
    if (!bad) return;
    const x = first < 0 ? 0 : at.getX(first), y = first < 0 ? 0 : at.getY(first), z = first < 0 ? 0 : at.getZ(first);
    const geometry = node.geometry.clone();
    const position = geometry.attributes.position, index = geometry.index, normal = geometry.attributes.normal;
    const count = index ? index.count : position.count;
    for (let t = 0; t + 2 < count; t += 3) {
      const corners = [0, 1, 2].map(function (k) { return index ? index.getX(t + k) : t + k; });
      if (corners.every(good)) continue;
      for (let k = t; k < t + 3; k++) { if (index) index.setX(k, Math.max(first, 0)); else position.setXYZ(k, x, y, z); }
    }
    for (let i = 0; i < at.count; i++) if (!good(i)) {
      position.setXYZ(i, x, y, z);
      if (normal) normal.setXYZ(i, 0, 1, 0);
    }
    geometry.boundingBox = null;
    geometry.boundingSphere = null;
    node.geometry = geometry;
    if (node.isInstancedMesh) { node.boundingBox = null; node.boundingSphere = null; }
    if (first < 0 && node.children.length === 0) empty.push(node);
  });
  for (const node of empty) if (node.parent) node.parent.remove(node);
}
"""


def chain_wrapper(fill: float) -> str:
    wrapper = WRAPPER.replace(_FIT, "  __finite404(root);\n" + _TILT + _FIT, 1).replace("0.95 / extent", f"{fill} / extent", 1)
    return wrapper.replace(_EXPORT_LINE, _FINITE_FUNCTION + "\n" + _EXPORT_LINE, 1)


_SHRINK = "  __shrinkTextures404(THREE, root, 4100000);\n"
_SHARP = "  for (const texture of __textures404(root).keys()) texture.anisotropy = 16;\n"
_BAKE = "  __bake404(THREE, root);\n"
_BAKE_FUNCTION = """
function __bake404(THREE, root) {
  root.updateMatrixWorld(true);
  if (__vertices404(root) > 250000) return;
  const instance = new THREE.Matrix4();
  const offset = new THREE.Matrix4();
  const places = new Map();
  const glasses = new Map();
  const reversed = function (geometry) {
    const count = geometry.index ? geometry.index.count : geometry.attributes.position.count;
    const order = new Uint32Array(count - (count % 3));
    for (let i = 0; i < order.length; i++) {
      const corner = i - (i % 3) + [0, 2, 1][i % 3];
      order[i] = geometry.index ? geometry.index.getX(corner) : corner;
    }
    geometry.setIndex(new THREE.BufferAttribute(order, 1));
    return geometry;
  };
  const thick = function (material, grown) {
    if (!material || !(material.transmission > 0) || !(material.thickness > 0) || !(Math.abs(grown - 1) > 0.000001)) return material;
    if (!glasses.has(material)) glasses.set(material, new Map());
    const made = glasses.get(material);
    if (!made.has(grown)) {
      const copy = material.clone();
      copy.thickness = material.thickness * grown;
      made.set(grown, copy);
    }
    return made.get(grown);
  };
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes.position) return;
    const place = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
    const turn = node.matrixWorld.determinant();
    const grown = Math.cbrt(Math.abs(turn));
    places.set(node, place);
    offset.makeTranslation(-place.x, -place.y, -place.z);
    node.material = Array.isArray(node.material) ? node.material.map(function (one) { return thick(one, grown); }) : thick(node.material, grown);
    if (node.isInstancedMesh) {
      node.instanceMatrix = node.instanceMatrix.clone();
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, instance);
        node.setMatrixAt(i, instance.premultiply(node.matrixWorld).premultiply(offset));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
      if (turn < 0) node.geometry = reversed(node.geometry.clone());
      return;
    }
    let geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    geometry.applyMatrix4(offset);
    if (node.isMesh && turn < 0) geometry = reversed(geometry);
    node.geometry = geometry;
  });
  root.traverse(function (node) {
    const place = places.get(node);
    let up = new THREE.Vector3();
    for (let p = node.parent; p && p !== root.parent; p = p.parent) {
      const q = places.get(p);
      if (q) { up = q; break; }
    }
    if (place) node.position.copy(place).sub(up); else node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
    node.updateMatrix();
  });
  root.updateMatrixWorld(true);
}
"""


def last_wrapper(wrapper: str) -> str:
    wrapper = wrapper.replace(_SHRINK, _SHRINK + _SHARP, 1).replace(_FIT, _BAKE + _FIT, 1)
    return wrapper.replace(_EXPORT_LINE, _BAKE_FUNCTION + "\n" + _EXPORT_LINE, 1)


_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")


_WS_ARG = r"([^,()]+(?:\([^()]*\))?[^,()]*)"


def _nonuniform_scales(raw: str) -> int:
    n = 0
    for m in re.finditer(r"\.scale(?:\.set)?\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", raw or ""):
        n += len({x.strip() for x in m.group(1, 2, 3)}) > 1
    n += len(re.findall(r"\.scale\.[xyz]\s*\*?=", raw or ""))
    return n


FACTORY_JS = Path(__file__).with_name("factory.js").read_text(encoding="utf-8").strip() + "\n\n"
FACTORY_LINES = FACTORY_JS.count("\n")
_LINE_REF = re.compile(r"\bline (\d+)(?![\d.])|\((\d+)(?=:\d+\))")


def library_lines_removed(errors: str) -> str:
    def back(found: re.Match[str]) -> str:
        number = int(found.group(1) or found.group(2))
        if number <= FACTORY_LINES:
            return found.group(0)
        return f"line {number - FACTORY_LINES}" if found.group(1) else f"({number - FACTORY_LINES}"
    return _LINE_REF.sub(back, errors)


class ModelCalls(Protocol):
    def create(self, *, request_id: int = 0, **params: Unpack[ResponseCreateParamsBase]) -> Response: ...


class Renderer(Protocol):
    def render(self, source: str, options: RenderOptions) -> bytes: ...


def grid_of(tiles: list[bytes], options: RenderOptions) -> bytes:
    count = len(tiles)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    size, gap = options.img_size, options.gap
    sheet = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 255))
    for index, tile in enumerate(tiles):
        image = Image.open(io.BytesIO(tile)).convert("RGBA")
        sheet.paste(image, ((index % cols) * (size + gap), (index // cols) * (size + gap)))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


class RendererSpent(RenderUnavailable):
    pass


class PatientRenderer:
    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self.drawn: set[str] = set()
        self.exceeded = 0
        self.give_ups = 0
        self.view_by_view = False
        self.deadly: set[str] = set()

    def over(self, room: int) -> bool:
        return len(self.drawn) >= MOST_RENDERS - room

    def render(self, source: str, options: RenderOptions) -> bytes:
        if _render_key(source, options) not in self.drawn and self.over(0):
            raise _render_capped()
        return self._tiled(source, options)

    def _tiled(self, source: str, options: RenderOptions) -> bytes:
        before = self.give_ups
        if not (self.view_by_view) or len(options.thetas) < 2:
            try:
                return self._patient(source, options)
            except RenderRejected as rejection:
                if len(options.thetas) < 2 or "RENDER_TIMEOUT:" not in rejection.detail_json:
                    raise
        tiles = [self._patient(source, replace(options, thetas=(theta,), phis=(phi,)))
                 for theta, phi in zip(options.thetas, options.phis, strict=True)]
        if self.give_ups > before:
            self.give_ups -= 1
            self.view_by_view = True
        return grid_of(tiles, options)

    def _give_up(self, error: Exception) -> RenderRejected:
        if self.give_ups >= RRA_GIVE_UPS:
            raise RendererSpent(f"Renderer request failed: {error}") from error
        self.give_ups += 1
        return _render_timeout()

    def _patient(self, source: str, options: RenderOptions) -> bytes:
        waits = iter(RENDER_WAITS_LATER if self.give_ups else RENDER_WAITS)
        timeouts = 0
        throttled = 0
        gateway = 0
        lost = 0
        busy = 2
        while True:
            try:
                image = self._renderer.render(source, options)
                self.drawn.add(_render_key(source, options))
                return image
            except RenderRejected as rejection:
                timeouts += 1
                if "TIMEOUT_EXCEEDED" in rejection.detail_json:
                    self.exceeded += 1
                if "TIMEOUT_EXCEEDED" not in rejection.detail_json or timeouts > RENDER_TIMEOUT_RETRIES:
                    raise
            except RenderUnavailable as error:
                response = getattr(error.__cause__, "response", None)
                if getattr(response, "status_code", None) in GATEWAY_CODES:
                    gateway += 1
                    if gateway > len(RENDER_GATEWAY_WAITS):
                        raise self._give_up(error) from error
                    time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])
                    continue
                if getattr(response, "status_code", None) == 503:
                    lost += 1
                    if lost > (0 if source in self.deadly else RENDER_LOST_RETRIES):
                        self.deadly.add(source)
                        raise self._give_up(error) from error
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if getattr(response, "status_code", None) == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                wait = next(waits, None)
                if wait is None:
                    if getattr(response, "status_code", None) is None:
                        raise self._give_up(error) from error
                    raise
                time.sleep(wait)
            except (ExchangePending, WitnessError):
                raise
            except Exception as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if status not in GATEWAY_CODES:
                    raise
                gateway += 1
                if gateway > len(RENDER_GATEWAY_WAITS):
                    raise self._give_up(error) from error
                time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])


def _render_key(source: str, options: RenderOptions) -> str:
    return hashlib.sha256(json.dumps([options.query(), source], sort_keys=True).encode()).hexdigest()


def _render_capped() -> RenderRejected:
    return RenderRejected(json.dumps({"error": "RENDER_CAP: the per-image preview render allowance is spent."}))


def _render_timeout() -> RenderRejected:
    detail = "RENDER_TIMEOUT: the renderer could not finish this module in time. Make it lighter: "
    return RenderRejected(json.dumps({"error": detail + "fewer meshes, fewer vertices, lower segment counts."}))


OVERLOAD_WAITS = (5, 10, 15, 20)
OVERLOADED = ("Unusable provider response", "Recorded witness capture failed", "currently overloaded", "server_is_overloaded",
              "HTTP 429",
              "Error code: 500", "Error code: 502", "Error code: 503", "Error code: 504", "Bad Gateway", "Gateway Timeout",
              "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
CREDENTIAL_SIGNS = ("credential", "subscription")


class CallFailed(Exception):
    pass


PASSED = (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable, *_TD_TRANSPORT)


@dataclass
class Module:
    raw: str
    source: str
    views: list[bytes] = field(default_factory=list)
    paints: list[bytes] = field(default_factory=list)
    sides: bytes = b""


@dataclass
class Call:
    request_id: int
    model: str
    instructions: str
    content: list[dict[str, Any]]
    effort: str
    max_output_tokens: int
    text: dict[str, Any] | None = None
    keep_cut: bool = False
    estimate: float = 0.0


def extract_source(text: str) -> str | None:
    text = text.strip()
    blocks = [b for b in re.findall(r"```(?:javascript|js|mjs)?[^\n]*\n([\s\S]*?)```", text) if _EXPORT.search(b)]
    if blocks:
        text = blocks[-1].strip()
    return text if _EXPORT.search(text) else None


_EXP_OPERAND = r"(?:\d+(?:\.\d+)?|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\[\]\n]*\])*(?:\([^()\n]*\))?|\([^()\n]*\))"
_UNARY_POW = re.compile(r"-\s*(" + _EXP_OPERAND + r")\s*\*\*\s*(-?\s*" + _EXP_OPERAND + r")")
_PREFIX_WORDS = ("return", "typeof", "case", "yield", "void", "in", "of", "else", "do")


def exponent_safe(source: str) -> str:
    out, last = [], 0
    for m in _UNARY_POW.finditer(source):
        before = source[:m.start()].rstrip()
        prev = before[-1:] if before else ""
        word = re.search(r"[A-Za-z_$][\w$]*$", before)
        if prev and (prev.isalnum() or prev in "_$)]}\"'`") and not (word and word.group(0) in _PREFIX_WORDS):
            continue
        out += [source[last:m.start()], f"-({m.group(1)} ** {m.group(2)})"]
        last = m.end()
    return "".join(out) + source[last:] if out else source

def pow_safe(source: str) -> str:
    source = exponent_safe(source)
    try:
        return fix_unary_pow(source)
    except Exception:
        return source


def normalize(source: str, wrapper: str = WRAPPER) -> str:
    source = pow_safe(source)
    match = _EXPORT.search(source)
    if match is None:
        return source
    inner = source[: match.start()] + "function __asset404(" + source[match.end():]
    return inner + "\n" + wrapper


def words(text: str) -> dict[str, Any]:
    return {"type": "input_text", "text": text}


def picture(data: bytes) -> dict[str, Any]:
    return {"type": "input_image", "image_url": data_url(data), "detail": "high"}


class Line:
    def __init__(self, image: bytes, calls: ModelCalls, renderer: Renderer) -> None:
        self.image, self.calls = image, calls
        self.renderer, self.budget = PatientRenderer(renderer), Budget()
        self.target = {"type": "input_image", "image_url": png_data_url(image), "detail": "high"}
        self.slanted = photo.slanted_long_object(image)
        self.instructions = (prompts.GENERATE_CHAIN_SLANT if self.slanted else prompts.GENERATE_CHAIN) + prompts.FAC_DOC
        self.wrapper = chain_wrapper(FILL)
        self.background, self.square = photo_background(image), object_square(image)
        closeup = object_closeup(image)
        self.closeup = [picture(closeup)] if closeup is not None else []
        self.cut: set[int] = set()
        self.best: str | None = None
        self.edited = False

    def wrap(self, raw: str) -> str:
        return FACTORY_JS + normalize(raw, self.wrapper)

    def worst(self, call: Call, output: int) -> float:
        chars = len(call.instructions) + sum(len(part.get("text", "")) for part in call.content)
        return exact_case(call.model, chars, sum(part["type"] == "input_image" for part in call.content), output)

    def room(self, call: Call, kept: float = 0.0) -> int:
        return int((CREDIT_LIMIT * (1 - KEPT) - self.budget.credits - kept - self.worst(call, 0)) // PRICING["models"][call.model]["output_credits_per_token"])

    def asked(self, pool: ThreadPoolExecutor, calls: list[Call]) -> list[Response | None]:
        for call in calls:
            call.estimate = self.worst(call, call.max_output_tokens)
        held = [self.budget.reserve(call.estimate) for call in calls]
        sent = [pool.submit(self._dispatch, call) if fits else None for call, fits in zip(calls, held, strict=True)]
        return [one.result() if one is not None else None for one in sent]

    def _dispatch(self, call: Call) -> Response | None:
        usage = None
        params: dict[str, Any] = {"model": call.model, "store": False, "service_tier": "default", "reasoning": {"effort": call.effort},
                                  "max_output_tokens": min(call.max_output_tokens, WALL_CAP), "instructions": call.instructions,
                                  "input": cast(ResponseInputParam, [{"role": "user", "content": call.content}])}
        if call.text is not None:
            params["text"] = call.text
        try:
            result = self._create(call.request_id, params)
            usage = result.usage
            if usage is None:
                raise CallFailed(f"call {call.request_id}: reply without usage")
            if result.status == "completed":
                return result
            if result.status == "incomplete" and getattr(result.incomplete_details, "reason", None) == "max_output_tokens" and call.keep_cut:
                self.cut.add(call.request_id)
                return result
            return None
        except APIConnectionError:
            raise
        except APIError as error:
            if self.edited and getattr(error, "status_code", None) in REFUSED:
                return None
            raise CallFailed(f"call {call.request_id}: {error}") from error
        except ValueError as error:
            if not any(sign in str(error).lower() for sign in CREDENTIAL_SIGNS):
                raise
            raise CallFailed(f"call {call.request_id}: {error}") from error
        finally:
            self.budget.settle(call.estimate, call.model, usage)

    def _create(self, request_id: int, params: dict[str, Any]) -> Response:
        waits, drops = iter(OVERLOAD_WAITS), iter(TD_WAITS)
        attempts = JOIN_ATTEMPTS + len(OVERLOAD_WAITS) + len(TD_WAITS)
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                return self.calls.create(request_id=request_id, **params)
            except APITimeoutError:
                if attempt == JOIN_ATTEMPTS - 1 or last:
                    raise
            except _TD_TRANSPORT:
                drop = next(drops, None)
                if drop is None or last:
                    raise
                time.sleep(drop)
            except APIError as error:
                wait = next(waits, None)
                if wait is None or last or not any(sign in str(error) for sign in OVERLOADED):
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")

    def module_call(self, request_id: int, model: str, effort: str, extra: list[dict[str, Any]], most: int) -> Call:
        return Call(request_id, model, self.instructions, [words(prompts.TARGET), self.target, *self.closeup, *extra], effort, most)

    def drawn(self, raw: str) -> Module:
        source = self.wrap(raw)
        front = self.renderer.render(source, FRONT_JUDGE)
        module = Module(raw, source, zoomed_views(front), [], to_jpeg(self.renderer.render(source, GRID_VIEW)))
        if self.background:
            with suppress(RenderRejected):
                module.paints = zoomed_views(front, paint=self.renderer.render(source, replace(FRONT_JUDGE, bg_color=self.background)))
        return module

    def told(self, pool: ThreadPoolExecutor, call: Call, key: str) -> Any:
        reply = self.asked(pool, [call])[0]
        try:
            return json.loads(reply.output_text)[key] if reply is not None else None
        except (ValueError, TypeError, KeyError):
            return None

    def text_read(self, pool: ThreadPoolExecutor) -> str:
        ask = Call(TEXT_READ_ID, SOL, prompts.TR_SYSTEM, [words(prompts.TR_USER), self.target, *self.closeup], "high", 16384, text=prompts.tr_schema())
        items = [item for item in (self.told(pool, ask, "texts") or [])[:12] if readable(item.get("text", ""))]
        if not items:
            return ""
        second = self.told(pool, replace(ask, request_id=TEXT_CHECK_ID, effort="max"), "texts")
        agreed = {text_key(item.get("text", "")) for item in second} if second is not None else None
        lines = [f'- "{str(item["text"]).strip()}" on {item.get("where", "")}; colour: {item.get("colour", "")}; style: {item.get("style", "")}; size: {item.get("size", "")}'
                 for item in items if agreed is None or text_key(item["text"]) in agreed]
        return prompts.TEXT_BLOCK + "\n".join(lines) if lines else ""

    def draft(self, pool: ThreadPoolExecutor) -> Module | None:
        guard = [words(prompts.DRAFT_GUARD)]
        for request_id, model, effort, extra, most in ((DRAFT_ID, ASTRA63, "high", [], DRAFT_MOST), (REDRAFT_ID, SOL, "high", guard, REDRAFT_MOST), (REDRAFT_ID + 5, SOL, "xhigh", guard, WALL_CAP)):
            reply = self.asked(pool, [self.module_call(request_id, model, effort, extra, most)])[0]
            raw = extract_source(reply.output_text) if reply is not None else None
            made = self.repaired(pool, request_id, fix_module(raw)) if raw is not None else None
            if made is not None:
                return made
        return None

    def repaired(self, pool: ThreadPoolExecutor, request_id: int, raw: str) -> Module | None:
        try:
            return self.drawn(raw)
        except RenderRejected as rejection:
            errors = rejection.detail_json
        count = vertex_count(errors)
        call = self.module_call(request_id + REPAIR_OFFSET, SOL, "high", [words(
            prompts.vertex_repair(count, VERTEX_LIMIT, VERTEX_GOAL, raw) if count else prompts.REPAIR.format(errors=library_lines_removed(errors), source=raw))], REPAIR_MOST)
        if count:
            call.instructions = prompts.patch_instructions(self.instructions)
        reply = self.asked(pool, [call])[0]
        if reply is None:
            return None
        fixed = patched(raw, reply.output_text, extract_source).code if count else extract_source(reply.output_text)
        if fixed is None or not _EXPORT.search(fixed):
            return None
        with suppress(RenderRejected):
            return self.drawn(fix_module(fixed))
        return None

    def face_on(self, pool: ThreadPoolExecutor, draft: Module) -> None:
        if self.slanted or not self.thin(draft.source.replace(_TILT, "", 1)):
            return
        ask = Call(FACE_ON_ID, SOL, prompts.FO_SYSTEM, [words(prompts.FO_USER), self.target], "high", 2048, text=prompts.fo_schema())
        if self.told(pool, ask, "answer") == "yes":
            self.instructions = self.instructions.replace(prompts.FO_OLD, prompts.FO_NEW, 1)

    def thin(self, level: str) -> bool:
        boxes = []
        for theta in (0, 90):
            try:
                drawn = self.renderer.render(level, replace(LEVEL_VIEW, thetas=(theta,)))
            except RenderRejected:
                return False
            with Image.open(io.BytesIO(drawn)) as opened:
                rgb = opened.convert("RGB").resize((measure_own.S, measure_own.S), Image.Resampling.BILINEAR)
            ys, xs = np.nonzero(measure_own.render_mask(np.asarray(rgb).astype(np.float32)))
            if len(ys) <= 20:
                return False
            boxes.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
        if max(high for high, _ in boxes) >= FO_FLAT * max(wide for _, wide in boxes):
            return False
        rgb = measure_own.rgb256(self.image)
        bg, noise, band = measure_own._plane(rgb)
        outline = next((found for found in (measure_own._seg(rgb, bg, noise, band, k) for k in (1.0, 0.75, 0.5)) if found is not None), None)
        return outline is not None and 1.0 / measure_own.aspect(outline) >= FO_PHOTO

    def first_edit(self, pool: ThreadPoolExecutor, draft: Module) -> Module:
        painted = len(draft.paints) == len(draft.views)
        shown = [picture(side_by_side(self.square, view)) for view in (draft.paints if painted else draft.views)]
        call = self.module_call(EDIT_ID, ASTRA63, "high", [
            words(prompts.VIEWS + (prompts.PAINTED if painted else "") + prompts.PAIRED), *shown, picture(draft.sides),
            words(prompts.EDIT_LINES.format(source=lineedit.numbered(draft.raw), focus=prompts.FIRST_EDIT + (prompts.PLAYBOOK if self.slanted else "")))], EDIT_MOST)
        call.instructions, call.keep_cut = prompts.line_instructions(self.instructions), True
        call.max_output_tokens = min(EDIT_MOST, self.room(call))
        if call.max_output_tokens < EDIT_LEAST:
            return draft
        raw = self.mended(draft.raw, self.asked(pool, [call])[0])
        return Module(raw, self.wrap(raw)) if raw is not None else draft

    def mended(self, raw: str, reply: Response | None) -> str | None:
        if reply is None:
            return None
        changes = lineedit.placed(raw, reply.output_text)
        whole = None if changes or reply.status != "completed" else extract_source("\n".join(lineedit.unlabelled(reply.output_text.split("\n"))))
        tries, asked = [changes] if changes else [], 0
        while (tries or whole) and asked <= MOST_MENDS:
            some = tries.pop(0) if tries else None
            made, whole = fix_module(lineedit.built(raw, some) if some is not None else whole), None
            if made == raw or not _EXPORT.search(made) or _heavy(made):
                continue
            exceeded, asked = self.renderer.exceeded, asked + 1
            try:
                self.renderer.render(self.wrap(made), sight.CORNER)
            except RenderRejected as rejection:
                if some is changes:
                    tries = lineedit.without_one(changes, library_lines_removed(rejection.detail_json))
                continue
            return made if self.renderer.exceeded == exceeded else None
        return None

    def sound(self, pool: ThreadPoolExecutor, module: Module, before: Module) -> Module:
        if _flagged(module.raw):
            module = self.unstretched(pool, module) or before
        if _heavy(module.raw):
            module = self.faster(pool, module) or (module if _heavy(before.raw) else before)
        return module

    def unstretched(self, pool: ThreadPoolExecutor, module: Module) -> Module | None:
        for number, ask in enumerate(prompts.UNSTRETCH):
            call = self.module_call(STRETCH_ID + number, SOL, "xhigh", [words(prompts.WHOLE.format(focus=" " + ask, source=module.raw))], WALL_CAP)
            reply = self.asked(pool, [call])[0]
            raw = extract_source(reply.output_text) if reply is not None else None
            if raw is not None and not _flagged(raw := fix_module(raw)) and _nonuniform_scales(raw) <= _nonuniform_scales(module.raw) and self.draws(raw):
                return Module(raw, self.wrap(raw))
        return None

    def faster(self, pool: ThreadPoolExecutor, module: Module) -> Module | None:
        work = texcost.texture_work(module.raw)
        if work is None or work.ms < texcost.LIMIT_MS:
            return None
        call = self.module_call(SPEED_REPAIR_ID, SOL, "high", [words(prompts.speed_repair(work.heaviest(SPEED_HINTS), module.raw))], SPEED_MOST)
        call.instructions = prompts.patch_instructions(self.instructions)
        reply = self.asked(pool, [call])[0]
        raw = patched(module.raw, reply.output_text, extract_source).code if reply is not None else None
        if raw is None or not _EXPORT.search(raw) or _flagged(raw := fix_module(raw)) or _heavy(raw) or not self.draws(raw):
            return None
        return Module(raw, self.wrap(raw))

    def draws(self, raw: str) -> bool:
        try:
            self.renderer.render(self.wrap(raw), sight.CORNER)
        except RenderRejected:
            return False
        return True

    def looked(self, eye: sight.Sight, source: str) -> tuple[sight.Found, sight.Shown] | None:
        for _ in range(EYE_TRIES):
            with suppress(RenderRejected):
                found = eye.find(source)
                return found, self.judged(eye, source, found)
        return None

    def judged(self, eye: sight.Sight, source: str, found: sight.Found) -> sight.Shown:
        last = self.last(source)
        return eye.shown(last, eye.judge(last) or found.cam)

    def last(self, source: str) -> str:
        return source.removesuffix(self.wrapper) + last_wrapper(self.wrapper)

    def rounds(self, pool: ThreadPoolExecutor, kept: Module) -> None:
        eye = sight.Sight(self.image, self.renderer.render)
        looked = self.looked(eye, kept.source)
        if looked is None:
            return
        found, shown = looked
        for turn in range(MOST_ROUNDS):
            try:
                raw = None if self.renderer.over(ROUND_RENDERS) else self.fixed(pool, eye, found, kept, shown, turn)
                if raw is None:
                    return
                if raw == kept.raw or _flagged(raw):
                    continue
                child = Module(raw, self.wrap(raw))
                seen = self.judged(eye, child.source, found)
            except RenderRejected:
                continue
            if self.wins(pool, eye, seen, shown, turn):
                kept, shown, self.best = child, seen, child.source

    def fixed(self, pool: ThreadPoolExecutor, eye: sight.Sight, found: sight.Found, kept: Module, shown: sight.Shown, turn: int) -> str | None:
        small = picture(eye.alone(shown))

        def edit(faults: str, seen: list[dict[str, Any]]) -> Call:
            call = self.module_call(ROUND_ID + turn, ASTRA63, ROUND_EFFORT, [*seen, words(critic.EDIT.format(source=lineedit.numbered(kept.raw), focus=critic.FIX.format(faults=faults)))], ROUND_MOST)
            call.instructions, call.keep_cut = prompts.line_instructions(self.instructions), True
            return call

        if self.room(edit("", [small] * 5), ROUND_ASKS) < ROUND_LEAST or self.budget.calls + ROUND_CALLS > CALL_LIMIT:
            return None
        said = self.asked(pool, [Call(CRITIC_ID + turn, ASTRA63, critic.SYSTEM, [small, words(critic.QUESTION)], critic.EFFORT, critic.OUTPUT)])[0]
        if said is None or not said.output_text.strip():
            return None
        pictures, tall = eye.pair(kept.source, found)
        side, height = critic.camera_words(found.cam.az, found.cam.el)
        call = edit(said.output_text.strip(), [words(critic.PAIR.format(count=len(pictures), side=side, height=height, parts="upper and lower half" if tall else "left and right half")),
                                               *map(picture, pictures), words(critic.RING), picture(to_jpeg(eye.ring(kept.source, found))), words(critic.ALONE), small])
        call.max_output_tokens = min(ROUND_MOST, self.room(call, VOTES_KEPT))
        return self.mended(kept.raw, self.asked(pool, [call])[0]) or kept.raw

    def wins(self, pool: ThreadPoolExecutor, eye: sight.Sight, new: sight.Shown, old: sight.Shown, turn: int) -> bool:
        said: list[str | None] = []
        for question, *sizes in critic.LOOKS:
            asks = [Call(DUEL_ID + 10 * turn + len(said) + number, ASTRA63, critic.CHOOSER, [picture(page), words(question)], "high", critic.CHOOSER_OUTPUT, text=critic.FORM)
                    for number, page in enumerate((eye.duel(new, old, *sizes), eye.duel(old, new, *sizes)))]
            said += [reply.output_text if reply is not None else None for reply in self.asked(pool, asks)]
            if None in said[:2] or critic.lead(said):
                break
        return None not in said[:2] and critic.lead(said) >= 0

    def built(self) -> None:
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            self.instructions += self.text_read(pool)
            draft = self.draft(pool)
            if draft is None:
                return
            self.best = draft.source
            self.face_on(pool, draft)
            first = self.first_edit(pool, draft)
            first = self.sound(pool, first, draft)
            self.best, self.edited = first.source, True
            self.rounds(pool, first)

    def finished(self) -> str | None:
        if self.best is None or not self.best.endswith(self.wrapper):
            return self.best
        source, exceeded = self.last(self.best), self.renderer.exceeded
        try:
            self.renderer.render(source, sight.CORNER)
        except (RenderRejected, RendererSpent):
            return self.best
        return source if self.renderer.exceeded == exceeded else self.best


def run(image: bytes, calls: ModelCalls, renderer: Renderer) -> str:
    line = Line(image, calls, renderer)
    try:
        line.built()
    except RendererSpent:
        pass
    except PASSED:
        raise
    except Exception:
        if line.best is None:
            return fallback_module(image)
    return line.finished() or fallback_module(image)


def readable(text: object) -> bool:
    text = str(text).strip()
    return bool(text) and "illegible" not in text.lower() and not (text.startswith("[") and text.endswith("]"))


def text_key(text: object) -> str:
    return "".join(str(text).split()).casefold()


def vertex_count(errors: str) -> int:
    try:
        found = json.loads(errors)
        rules = {str(failure["rule"]) for failure in found["failures"]}
        count = (found.get("metrics") or {}).get("vertices")
        if not isinstance(count, int):
            count = int(str(found["failures"][0]["detail"]).split(">")[0].strip())
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return 0
    return count if rules == {"VERTEX_LIMIT_EXCEEDED"} and count > VERTEX_LIMIT else 0


def _nonuniform_scales(raw: str) -> int:
    count = sum(len({x.strip() for x in found.group(1, 2, 3)}) > 1
                for found in re.finditer(r"\.scale(?:\.set)?\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", raw))
    return count + len(re.findall(r"\.scale\.[xyz]\s*\*?=", raw))


def _flagged(raw: str) -> bool:
    return stretches_whole_object(raw) or stretches_by_edits(raw)


def _heavy(raw: str) -> bool:
    work, cost = texcost.texture_work(raw), geocost.geometry_work(raw)
    return work is not None and work.ms >= texcost.LIMIT_MS or cost is not None and cost.ms >= geocost.LIMIT_MS

function __probes404(THREE, root) {
  const f = Math.fround, count = 7400;
  const meshes = [];
  root.updateMatrixWorld(true);
  root.traverseVisible(function (mesh) {
    if (!mesh.layers.isEnabled(0) || !mesh.isMesh) return;
    const geometry = mesh.geometry, spots = geometry.attributes.position;
    if (!spots || !spots.count) return;
    const index = geometry.index, length = index ? index.count : spots.count;
    const from = geometry.drawRange.start, end = Math.min(length, from + geometry.drawRange.count);
    const groups = [];
    if (Array.isArray(mesh.material)) {
      for (const group of geometry.groups) {
        const material = mesh.material[group.materialIndex];
        if (!material || !material.visible) continue;
        const a = Math.max(from, group.start), b = Math.min(end, group.start + group.count);
        if (b > a) groups.push({ first: a, end: b, paint: __paint404(THREE, material) });
      }
    } else if (mesh.material && mesh.material.visible && end > from) {
      groups.push({ first: from, end: end, paint: __paint404(THREE, mesh.material) });
    }
    if (!groups.length) return;
    const places = [], one = new THREE.Matrix4(), tint = new THREE.Color();
    for (let i = 0; i < (mesh.isInstancedMesh ? mesh.count : 1); i++) {
      if (mesh.isInstancedMesh) mesh.getMatrixAt(i, one); else one.identity();
      one.premultiply(mesh.matrixWorld);
      tint.setRGB(1, 1, 1);
      if (mesh.instanceColor) mesh.getColorAt(i, tint);
      places.push({ m: Float32Array.from(mesh.isInstancedMesh ? one.elements : mesh.matrixWorld.elements), r: f(tint.r), g: f(tint.g), b: f(tint.b) });
    }
    const xyz = new Float32Array(spots.count * 3), uv = new Float32Array(spots.count * 2), rgba = new Float32Array(spots.count * 4);
    const color = geometry.attributes.color, map = geometry.attributes.uv;
    const coded = function (value) { const c = f(Math.round(Math.sqrt(Math.max(0, Math.min(1, value))) * 255) / 255); return f(c * c); };
    for (let i = 0; i < spots.count; i++) {
      xyz[3 * i] = spots.getX(i); xyz[3 * i + 1] = spots.getY(i); xyz[3 * i + 2] = spots.getZ(i);
      if (map) { uv[2 * i] = map.getX(i); uv[2 * i + 1] = map.getY(i); }
      rgba[4 * i] = color ? coded(color.getX(i)) : 1; rgba[4 * i + 1] = color ? coded(color.getY(i)) : 1; rgba[4 * i + 2] = color ? coded(color.getZ(i)) : 1;
      rgba[4 * i + 3] = color && color.itemSize === 4 ? f((Math.round(color.getW(i) * 255) & 255) / 255) : 1;
    }
    meshes.push({ xyz: xyz, uv: uv, rgba: rgba, index: index, places: places, groups: groups, size: spots.count });
  });
  const covers = function (paint, alpha) { return alpha >= paint.alphaTest && (paint.opaque || alpha > 0); };
  const visit = function (covered, use) {
    for (const mesh of meshes) {
      const at = new Float32Array(mesh.size * 3);
      for (const place of mesh.places) {
        const m = place.m, p = mesh.xyz;
        for (let i = 0; i < at.length; i += 3) {
          for (let k = 0; k < 3; k++) at[i + k] = f(f(f(f(m[k] * p[i]) + f(m[4 + k] * p[i + 1])) + f(m[8 + k] * p[i + 2])) + m[12 + k]);
        }
        for (const group of mesh.groups) {
          const paint = group.paint, solid = paint.opaque ? 1 : paint.opacity;
          if (solid < f(0.045) || (covered && covered.get(group) === false)) continue;
          for (let i = group.first; i + 2 < group.end; i += 3) {
            const a = mesh.index ? mesh.index.getX(i) : i, b = mesh.index ? mesh.index.getX(i + 1) : i + 1, c = mesh.index ? mesh.index.getX(i + 2) : i + 2;
            if (a === b || b === c || c === a) continue;
            use(mesh, at, a, b, c, group, place, solid);
          }
        }
      }
    }
  };
  const weight = function (mesh, at, a, b, c, paint, solid) {
    let most = paint.opacity;
    if (paint.vertexColors) most = f(most * Math.max(mesh.rgba[4 * a + 3], mesh.rgba[4 * b + 3], mesh.rgba[4 * c + 3]));
    if (!covers(paint, most)) return 0;
    const ux = f(at[3 * b] - at[3 * a]), uy = f(at[3 * b + 1] - at[3 * a + 1]), uz = f(at[3 * b + 2] - at[3 * a + 2]);
    const vx = f(at[3 * c] - at[3 * a]), vy = f(at[3 * c + 1] - at[3 * a + 1]), vz = f(at[3 * c + 2] - at[3 * a + 2]);
    const x = f(f(uy * vz) - f(uz * vy)), y = f(f(uz * vx) - f(ux * vz)), z = f(f(ux * vy) - f(uy * vx));
    const area = f(Math.sqrt(f(f(f(x * x) + f(y * y)) + f(z * z))));
    return f(Math.min(f(0.02), area) * Math.min(1, f(solid * 2)));
  };
  const drawn = function (covered) {
    let total = 0;
    visit(covered, function (mesh, at, a, b, c, group, place, solid) { total += weight(mesh, at, a, b, c, group.paint, solid); });
    if (!(total > 0)) return new Float32Array(0);
    const next = __twister404(15000), uniform = function () { return Math.min(f(f(next()) / 4294967296), f(0.99999994)); };
    const probes = [];
    for (let n = 0; n < count; n++) {
      const area = uniform() * total;
      let i = uniform(), j = uniform();
      if (f(i + j) > 1) { i = f(1 - i); j = f(1 - j); }
      probes.push([area, i, j, n]);
    }
    probes.sort(function (p, q) { return p[0] - q[0] || p[3] - q[3]; });
    const samples = new Float32Array(count * 6), seen = new Uint8Array(count), alive = new Map();
    let area = 0, now = 0;
    visit(covered, function (mesh, at, a, b, c, group, place, solid) {
      const paint = group.paint, xyz = at, rgba = mesh.rgba, uv = mesh.uv;
      area += weight(mesh, at, a, b, c, paint, solid);
      while (now < count && probes[now][0] <= area) {
        const i = probes[now][1], j = probes[now][2], n = probes[now][3], k = f(f(1 - i) - j);
        now += 1;
        const mix = function (from, wide, o) { return f(f(f(from[wide * a + o] * i) + f(from[wide * b + o] * j)) + f(from[wide * c + o] * k)); };
        const x = mix(xyz, 3, 0), y = mix(xyz, 3, 1), z = mix(xyz, 3, 2);
        let r = f(paint.r * place.r), g = f(paint.g * place.g), l = f(paint.b * place.b), alpha = paint.opacity;
        if (paint.vertexColors) {
          r = f(r * mix(rgba, 4, 0)); g = f(g * mix(rgba, 4, 1)); l = f(l * mix(rgba, 4, 2));
          const w = rgba[4 * c + 3];
          alpha = f(alpha * f(f(w + f(f(rgba[4 * a + 3] - w) * i)) + f(f(rgba[4 * b + 3] - w) * j)));
        }
        if ((paint.map || paint.alphaMap) && f(f(f(x * x) + f(y * y)) + f(z * z)) <= 1) {
          const u = mix(uv, 2, 0), v = mix(uv, 2, 1);
          if (paint.map) {
            const t = paint.map, p = t.texel(u, v), n4 = t.channels === 4, dark = t.channels === 1;
            if (n4) alpha = f(alpha * f(t.pixels[p + 3] / 255));
            const look = function (value) { const s = dark ? f(value / 255) : f(value * f(1 / 255)); return t.srgb ? f(s * s) : s; };
            r = f(r * look(t.pixels[p])); g = f(g * look(t.pixels[dark ? p : p + 1])); l = f(l * look(dark ? t.pixels[p] : t.channels > 2 ? t.pixels[p + 2] : 0));
          }
          if (paint.alphaMap) {
            const t = paint.alphaMap, value = t.channels > 1 ? f(t.pixels[t.texel(u, v) + 1] / 255) : 0;
            alpha = f(alpha * (t.srgb ? f(value * value) : value));
          }
        }
        const holds = covers(paint, alpha);
        if (!covered) alive.set(group, alive.get(group) === true || holds);
        if (!holds) continue;
        alpha = f((paint.opaque ? 1 : alpha) * f(1 - f(f(0.74) * paint.transmission)));
        const gray = f(f(0.91) * f(1 - alpha));
        const shown = function (base, glow) { return f(f(f(Math.sqrt(Math.max(0, f(f(base * f(0.8)) + f(glow * f(0.75)))))) * alpha) + gray); };
        samples.set([x, y, z, shown(r, paint.er), shown(g, paint.eg), shown(l, paint.eb)], 6 * n);
        seen[n] = 1;
      }
    });
    if (!covered) for (const holds of alive.values()) if (!holds) return drawn(alive);
    let used = 0;
    for (let n = 0; n < count; n++) if (seen[n]) samples.copyWithin(6 * used++, 6 * n, 6 * n + 6);
    return samples.subarray(0, 6 * used);
  };
  return drawn(null);
}

function __paint404(THREE, material) {
  const f = Math.fround, color = material.color || { r: 1, g: 1, b: 1 }, glow = material.emissive || { r: 0, g: 0, b: 0 }, strength = material.emissiveIntensity || 0;
  const picture = function (texture) {
    if (!texture || !texture.image || !texture.image.data) return null;
    const width = texture.image.width, height = texture.image.height, data = texture.image.data, channels = data.length / (width * height);
    if (![1, 2, 3, 4].includes(channels)) return null;
    if (texture.matrixAutoUpdate) texture.updateMatrix();
    const half = texture.type === THREE.HalfFloatType, halved = function (h) { const e = h >> 10 & 31, m = h & 1023, v = e ? e === 31 ? Infinity : (1 + m / 1024) * 2 ** (e - 15) : m * 2 ** -24; return h >> 15 ? -v : v; };
    const pixels = data.BYTES_PER_ELEMENT === 1 ? data : Uint8Array.from(data, function (value) { return Math.round(Math.max(0, Math.min(1, half ? halved(value) : value)) * 255); });
    const e = Float32Array.from(texture.matrix.elements), clampS = texture.wrapS === THREE.ClampToEdgeWrapping, clampT = texture.wrapT === THREE.ClampToEdgeWrapping;
    const fine = function (x) { return Number.isFinite(x) ? x : 0; };
    const fold = function (x, held) { return held ? Math.max(0, Math.min(1, x)) : f(x - Math.floor(x)); };
    const texel = function (u, v) {
      u = fine(u); v = fine(v);
      const s = fold(fine(f(f(f(e[0] * u) + f(e[3] * v)) + e[6])), clampS);
      let t = fold(fine(f(f(f(e[1] * u) + f(e[4] * v)) + e[7])), clampT);
      if (texture.flipY) t = f(1 - t);
      const row = Math.min(height - 1, Math.floor(f(height * t))), col = Math.min(width - 1, Math.floor(f(width * s)));
      return (row * width + col) * channels;
    };
    return { pixels: pixels, channels: channels, srgb: texture.colorSpace === THREE.SRGBColorSpace, texel: texel };
  };
  return {
    r: f(color.r), g: f(color.g), b: f(color.b), er: f(glow.r * strength), eg: f(glow.g * strength), eb: f(glow.b * strength),
    opaque: material.transparent === false && material.blending === THREE.NormalBlending && material.alphaToCoverage === false,
    opacity: f(material.opacity), transmission: f(material.transmission || 0), vertexColors: material.vertexColors ? true : false, alphaTest: f(material.alphaTest || 0),
    map: picture(material.map), alphaMap: picture(material.alphaMap),
  };
}

function __twister404(seed) {
  const state = new Uint32Array(624);
  state[0] = seed;
  for (let i = 1; i < 624; i++) state[i] = Math.imul(1812433253, state[i - 1] ^ (state[i - 1] >>> 30)) + i;
  let at = 624;
  return function () {
    if (at === 624) {
      for (let i = 0; i < 624; i++) {
        const y = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7fffffff);
        state[i] = state[(i + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      at = 0;
    }
    let y = state[at++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  };
}

function __camera404(samples, target) {
  const f = Math.fround, turn = f(f(3.14159265359) / 180), side = 36, cells = side * side, most = Math.min(samples.length / 6, 7250);
  const px = new Float32Array(7250), py = new Float32Array(7250), pz = new Float32Array(7250), depth = new Float32Array(cells), who = new Int32Array(cells);
  const dot = function (a, x, y, z) { return f(f(f(a[0] * x) + f(a[1] * y)) + f(a[2] * z)); };
  const axes = function (cam) {
    const a = f(cam.az * turn), e = f(cam.el * turn), r = f(cam.roll * turn);
    const sa = f(Math.sin(a)), ca = f(Math.cos(a)), se = f(Math.sin(e)), ce = f(Math.cos(e)), sr = f(Math.sin(r)), cr = f(Math.cos(r));
    const z = [f(sa * ce), se, f(ca * ce)], x = [ca, 0, f(-sa)];
    const y = [f(f(z[1] * x[2]) - f(z[2] * x[1])), f(f(z[2] * x[0]) - f(z[0] * x[2])), f(f(z[0] * x[1]) - f(z[1] * x[0]))];
    return [x.map(function (v, i) { return f(f(v * cr) + f(y[i] * sr)); }), y.map(function (v, i) { return f(f(v * cr) - f(x[i] * sr)); }), z];
  };
  const rated = function (cam, limit) {
    const [bx, by, bz] = axes(cam), count = Math.min(most, limit), far = cam.distance;
    let x0 = 9, y0 = 9, x1 = -9, y1 = -9;
    for (let i = 0; i < count; i++) {
      const x = samples[6 * i], y = samples[6 * i + 1], z = samples[6 * i + 2];
      if (!(f(f(f(x * x) + f(y * y)) + f(z * z)) <= 1)) { px[i] = 0; py[i] = 0; pz[i] = -10; continue; }
      const deep = dot(bz, x, y, z), near = f(far / f(far - deep));
      px[i] = dot(bx, x, y, z) * near; py[i] = dot(by, x, y, z) * -near; pz[i] = deep;
      if (px[i] < x0) x0 = px[i];
      if (px[i] > x1) x1 = px[i];
      if (py[i] < y0) y0 = py[i];
      if (py[i] > y1) y1 = py[i];
    }
    const k = f((side - 3) / Math.max(f(0.001), Math.max(f(x1 - x0), f(y1 - y0))));
    const ox = f(side / 2 - f(k * f(f(x0 + x1) * 0.5))), oy = f(side / 2 - f(k * f(f(y0 + y1) * 0.5)));
    depth.fill(-10);
    for (let i = 0; i < count; i++) {
      const j = Math.trunc(f(f(py[i] * k) + oy)) * side + Math.trunc(f(f(px[i] * k) + ox));
      if (j >= 0 && j < cells && pz[i] > depth[j]) { depth[j] = pz[i]; who[j] = i; }
    }
    let error = 0;
    for (let y = 1; y < side - 1; y++) {
      for (let x = 1; x < side - 1; x++) {
        const i = y * side + x, full = depth[i] > -9;
        const beside = (depth[i - 1] > -9) + (depth[i + 1] > -9) + (depth[i - side] > -9) + (depth[i + side] > -9);
        const weight = full ? f(f(0.8) + f(beside * f(0.05))) : f(beside * f(0.13)), cover = target[4 * i + 3], off = f(weight - cover);
        error = f(error + f(off * off));
        if (full && cover > f(0.05)) {
          const s = 6 * who[i] + 3, r = f(samples[s] - target[4 * i]), g = f(samples[s + 1] - target[4 * i + 1]), b = f(samples[s + 2] - target[4 * i + 2]);
          const grey = f(f(f(r + g) + b) * f(0.33333)), hr = f(r - grey), hg = f(g - grey), hb = f(b - grey);
          const all = f(f(f(r * r) + f(g * g)) + f(b * b)), hue = f(f(f(hr * hr) + f(hg * hg)) + f(hb * hb));
          error = f(error + f(cover * Math.min(f(0.83), f(f(f(0.55) * all) + f(f(1.2) * hue)))));
        }
      }
    }
    const lift = f(f(Math.sin(f(cam.el * turn))) - f(0.245)), apart = f(f(far - 4.5) / f(0.9));
    const first = f(50 * f(1 - f(Math.cos(f(cam.az * turn))))), second = f(67 * f(1 - f(Math.cos(f(cam.roll * turn)))));
    return f(error + f(f(f(first + second) + f(85 * f(lift * lift))) + f(f(6 * f(apart * apart)) * f(0.12))));
  };
  const coarse = [];
  for (let i = 0; i < 16; i++) for (const el of [-65, -32, 0, 18, 36, 65]) for (const roll of [0, 90, -90, 180]) {
    const cam = { az: 22.5 * i, el: el, roll: roll, distance: 4 };
    coarse.push({ cam: cam, error: rated(cam, 2900) });
  }
  coarse.sort(function (a, b) { return a.error - b.error; });
  const seeds = [];
  for (const one of coarse) {
    const p = axes(one.cam);
    if (!seeds.some(function (seed) { const q = axes(seed); return dot(p[2], q[2][0], q[2][1], q[2][2]) > f(0.88) && dot(p[1], q[1][0], q[1][1], q[1][2]) > f(0.85); })) seeds.push(one.cam);
    if (seeds.length === 5) break;
  }
  let best = null;
  for (const seed of seeds) {
    let now = { cam: seed, error: rated(seed, 7250) };
    for (const step of [16, 8, 4, 2]) for (const axis of ['roll', 'az', 'el', 'roll', 'distance']) {
      const origin = now.cam;
      for (const sign of [-1, 1]) {
        const cam = Object.assign({}, origin);
        cam[axis] = axis === 'distance' ? Math.max(f(1.85), Math.min(9, f(origin.distance * f(1 + f(sign * step * f(0.025)))))) : f(origin[axis] + step * sign);
        const error = rated(cam, 7250);
        if (error < now.error) now = { cam: cam, error: error };
      }
    }
    if (best === null || now.error < best.error) best = now;
  }
  return best.cam;
}

function __goal404(text) {
  const key = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/', bytes = new Uint8Array(text.length / 4 * 3);
  for (let i = 0, at = 0; i < text.length; i += 4) {
    const word = key.indexOf(text[i]) << 18 | key.indexOf(text[i + 1]) << 12 | key.indexOf(text[i + 2]) << 6 | key.indexOf(text[i + 3]);
    bytes[at++] = word >> 16 & 255; bytes[at++] = word >> 8 & 255; bytes[at++] = word & 255;
  }
  const target = new Float32Array(5184), some = new Float32Array(bytes.buffer, 164, Math.floor((bytes.length - 164) / 4));
  for (let i = 0, at = 0; i < 1296; i++) if (bytes[i >> 3] >> (i & 7) & 1) for (let c = 0; c < 4; c++) target[4 * i + c] = some[at++];
  return target;
}

function __plate404(THREE, cam) {
  const words = [...new Uint32Array(new Float32Array([cam.az, cam.el, cam.roll, cam.distance]).buffer)], data = new Uint8Array(256);
  words.push(words.reduce(function (sum, word) { return (Math.imul(sum, 31) + word) >>> 0; }, 7));
  for (let i = 0; i < 64; i++) for (let c = 0; c < 4; c++) data[4 * i + c] = c === 3 || (3 * i + c < 160 && words[(3 * i + c) >> 5] >>> ((3 * i + c) & 31) & 1) ? 255 : 0;
  const texture = new THREE.DataTexture(data, 8, 8), paint = new THREE.MeshBasicMaterial({ map: texture }), root = new THREE.Group();
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.magFilter = THREE.NearestFilter;
  texture.minFilter = THREE.NearestFilter;
  texture.needsUpdate = true;
  paint.toneMapped = false;
  root.add(new THREE.Mesh(new THREE.PlaneGeometry(1, 1), paint));
  return root;
}

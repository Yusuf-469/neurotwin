// Minimal WebGL2 renderer, written for this project so the site needs no 3D library.
// Everything is drawn as instances of four small meshes: a rounded box, a person, a ball and a
// cylinder, lit by one shadow-casting sun plus sky light; flat floor effects (rings, glows) are
// blended on top. The picture fades to transparent at its edges, so it sits on any page.

export type Vec3 = readonly [number, number, number];
export type RGB = Vec3;
type Mat4 = Float32Array;

const FLOATS = 12; // position+yaw, scale+pitch, colour+glow
const SHADOW_SIZE = 2048;

// ---------------------------------------------------------------------------------- matrices
function mul(a: Mat4, b: Mat4): Mat4 {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function norm(a: Vec3): Vec3 {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
function lookAt(eye: Vec3, at: Vec3): Mat4 {
  const z = norm([eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]]);
  const x = norm(cross([0, 1, 0], z));
  const y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}
function perspective(fovY: number, aspect: number, near: number, far: number, shift: readonly [number, number]): Mat4 {
  const f = 1 / Math.tan(fovY / 2);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, -shift[0], -shift[1], (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0]);
}
const ortho = (w: number, h: number, near: number, far: number): Mat4 =>
  new Float32Array([1 / w, 0, 0, 0, 0, 1 / h, 0, 0, 0, 0, 2 / (near - far), 0, 0, 0, (far + near) / (near - far), 1]);

// ------------------------------------------------------------------------------------ meshes
interface MeshData { v: number[]; i: number[] } // v: x y z part nx ny nz

/** Box whose corners are small sphere patches; the shader sizes it, so every box in the scene
 *  keeps the same corner radius whatever its proportions. */
function roundedBox(k = 2): MeshData {
  const v: number[] = [], idx: number[] = [];
  const steps: [number, number][] = [];
  for (let i = k; i >= 0; i--) steps.push([-1, Math.tan((Math.PI / 4) * (i / k))]);
  for (let i = 0; i <= k; i++) steps.push([1, Math.tan((Math.PI / 4) * (i / k))]);
  const n = steps.length;
  for (let axis = 0; axis < 3; axis++) for (const side of [-1, 1]) {
    const base = v.length / 7;
    for (const [su, tu] of steps) for (const [sw, tw] of steps) {
      const d = [0, 0, 0], c = [0, 0, 0];
      d[axis] = side; d[(axis + 1) % 3] = su * tu; d[(axis + 2) % 3] = sw * tw;
      c[axis] = side; c[(axis + 1) % 3] = su; c[(axis + 2) % 3] = sw;
      v.push(c[0] / 2, c[1] / 2 + 0.5, c[2] / 2, 0, ...norm(d as unknown as Vec3));
    }
    for (let a = 0; a < n - 1; a++) for (let b = 0; b < n - 1; b++) {
      const p = base + a * n + b;
      idx.push(...(side > 0 ? [p, p + n, p + 1, p + 1, p + n, p + n + 1] : [p, p + 1, p + n, p + 1, p + n + 1, p + n]));
    }
  }
  return { v, i: idx };
}

/** Surface of revolution around the y axis from a list of [radius, height]. */
function lathe(profile: [number, number][], seg: number, part: number, into: MeshData = { v: [], i: [] }): MeshData {
  const base = into.v.length / 7;
  profile.forEach(([r, y], j) => {
    const [r0, y0] = profile[Math.max(0, j - 1)], [r1, y1] = profile[Math.min(profile.length - 1, j + 1)];
    for (let s = 0; s <= seg; s++) {
      const a = (s / seg) * Math.PI * 2;
      into.v.push(Math.cos(a) * r, y, Math.sin(a) * r, part, ...norm([Math.cos(a) * (y1 - y0), r0 - r1, Math.sin(a) * (y1 - y0)]));
    }
  });
  for (let j = 0; j < profile.length - 1; j++) for (let s = 0; s < seg; s++) {
    const p = base + j * (seg + 1) + s;
    into.i.push(p, p + seg + 1, p + 1, p + 1, p + seg + 1, p + seg + 2);
  }
  return into;
}
const ballProfile = (r: number, y: number, n = 8): [number, number][] =>
  Array.from({ length: n + 1 }, (_, i) => [Math.sin((i / n) * Math.PI) * r, y - Math.cos((i / n) * Math.PI) * r]);

const MESHES = {
  box: () => roundedBox(),
  person: () => lathe(ballProfile(0.18, 1.38), 12, 1, lathe([[0, 0], [0.2, 0.01], [0.23, 0.08], [0.21, 0.55], [0.26, 0.92], [0.2, 1.1], [0.08, 1.18], [0, 1.18]], 12, 0)),
  ball: () => lathe(ballProfile(0.5, 0.5, 10), 16, 0),
  tube: () => lathe([[0, 0], [0.499, 0], [0.5, 0.001], [0.5, 0.999], [0.499, 1], [0, 1]], 16, 0),
};
export type MeshName = keyof typeof MESHES;
const MESH_NAMES = Object.keys(MESHES) as MeshName[];

// ----------------------------------------------------------------------------------- batches
/** A growing list of instances. */
export class Batch {
  data = new Float32Array(FLOATS * 64);
  count = 0;
  add(x: number, y: number, z: number, sx: number, sy: number, sz: number, color: RGB, glow = 0, yaw = 0, pitch = 0): void {
    const o = this.count * FLOATS;
    if (o + FLOATS > this.data.length) {
      const bigger = new Float32Array(this.data.length * 2);
      bigger.set(this.data);
      this.data = bigger;
    }
    const d = this.data;
    d[o] = x; d[o + 1] = y; d[o + 2] = z; d[o + 3] = yaw;
    d[o + 4] = sx; d[o + 5] = sy; d[o + 6] = sz; d[o + 7] = pitch;
    d[o + 8] = color[0]; d[o + 9] = color[1]; d[o + 10] = color[2]; d[o + 11] = glow;
    this.count++;
  }
}
/** One batch per mesh. `fx` holds flat floor effects: pitch = shape (0 glow, 1 ring, 2 dashed
 *  ring), glow = opacity. */
export class Group {
  box = new Batch(); person = new Batch(); ball = new Batch(); tube = new Batch(); fx = new Batch();
  clear(): void { for (const b of [this.box, this.person, this.ball, this.tube, this.fx]) b.count = 0; }
}

// ----------------------------------------------------------------------------------- shaders
const PLACE = /* glsl */ `
layout(location=0) in vec4 aPos; layout(location=1) in vec3 aNrm;
layout(location=2) in vec4 iA; layout(location=3) in vec4 iB; layout(location=4) in vec4 iC;
uniform float uRound;
vec3 place(out vec3 n) {
  vec3 s = iB.xyz, p;
  if (uRound > 0.) {
    float r = min(uRound, .45 * min(s.x, min(s.y, s.z)));
    p = aPos.xyz * (s - 2. * r) + aNrm * r; p.y += r; n = aNrm;
  } else { p = aPos.xyz * s; n = normalize(aNrm / max(s, vec3(1e-3))); }
  float c = cos(iB.w), d = sin(iB.w);
  p.yz = vec2(p.y * c - p.z * d, p.y * d + p.z * c); n.yz = vec2(n.y * c - n.z * d, n.y * d + n.z * c);
  c = cos(iA.w); d = sin(iA.w);
  p.xz = vec2(p.x * c + p.z * d, p.z * c - p.x * d); n.xz = vec2(n.x * c + n.z * d, n.z * c - n.x * d);
  return p + iA.xyz;
}`;
const HEAD = "#version 300 es\nprecision highp float;\n";
const FADE = /* glsl */ `uniform vec4 uFade; float fade(vec3 w) { return 1. - smoothstep(uFade.z, uFade.w, length(w.xz - uFade.xy)); }`;

const SOLID_VS = `${HEAD}${PLACE}
uniform mat4 uVP, uSunVP; out vec3 vW, vN; out vec4 vC, vS; out float vPart;
void main() { vec3 n; vec3 w = place(n); vW = w; vN = n; vC = iC; vPart = aPos.w;
  vS = uSunVP * vec4(w + n * .06, 1.); gl_Position = uVP * vec4(w, 1.); }`;
const SOLID_FS = `${HEAD}precision highp sampler2DShadow;
in vec3 vW, vN; in vec4 vC, vS; in float vPart; out vec4 o;
uniform sampler2DShadow uShadow; uniform vec3 uSun, uSunCol, uSky, uBounce, uWarm; uniform float uNight; uniform vec4 uInside;
${FADE}
float lit() {
  vec3 s = vS.xyz * .5 + .5; if (s.z > 1.) return 1.;
  float a = 0.; for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) a += texture(uShadow, vec3(s.xy + vec2(x, y) * ${(1.2 / SHADOW_SIZE).toFixed(6)}, s.z - .0008));
  return a / 9.;
}
void main() {
  vec3 n = normalize(vN), base = mix(vC.rgb, vec3(.78, .6, .47), vPart * .75);
  vec3 c = base * (mix(uBounce, uSky, n.y * .5 + .5) + uSunCol * max(dot(n, uSun), 0.) * lit());
  vec2 e = smoothstep(vec2(0.), vec2(1.2), min(vW.xz - uInside.xy, uInside.zw - vW.xz));
  c += base * uWarm * uNight * e.x * e.y * (.55 + .45 * n.y);
  c *= mix(.78, 1., max(smoothstep(0., .55, vW.y), max(step(vW.y, .09), step(.6, n.y))));
  float glow = vC.a < 0. ? -vC.a * uNight : vC.a;
  c = mix(c, vC.rgb * 1.15, clamp(glow, 0., 1.));
  float a = fade(vW); o = vec4(pow(c, vec3(1. / 2.2)) * a, a);
}`;
const SHADOW_VS = `${HEAD}${PLACE} uniform mat4 uVP; void main() { vec3 n; gl_Position = uVP * vec4(place(n), 1.); }`;
const SHADOW_FS = `${HEAD}void main() {}`;
const FX_VS = `${HEAD}layout(location=0) in vec2 aQ; layout(location=2) in vec4 iA; layout(location=3) in vec4 iB; layout(location=4) in vec4 iC;
uniform mat4 uVP; out vec2 vQ; out vec3 vW; out vec4 vC; flat out float vShape; flat out float vSize;
void main() { vQ = aQ; vC = iC; vShape = iB.w; vSize = iB.x; vW = iA.xyz + vec3(aQ.x * iB.x, 0., aQ.y * iB.z) * .5; gl_Position = uVP * vec4(vW, 1.); }`;
const FX_FS = `${HEAD}in vec2 vQ; in vec3 vW; in vec4 vC; flat in float vShape; flat in float vSize; out vec4 o; ${FADE}
void main() {
  float r = length(vQ), a;
  if (vShape < .5) { a = max(0., 1. - r); a *= a; }
  else {
    float w = min(.45, .2 / vSize), px = fwidth(r);
    a = smoothstep(1., 1. - px, r) * smoothstep(1. - w - px, 1. - w, r);
    if (vShape > 1.5) a *= smoothstep(-.1, .1, sin(atan(vQ.y, vQ.x) * 8.));
  }
  a *= vC.a * fade(vW); o = vec4(pow(vC.rgb, vec3(1. / 2.2)) * a, a);
}`;

type Uniforms = Record<string, number | readonly number[] | Float32Array>;
interface Program { gl: WebGLProgram; at: Map<string, WebGLUniformLocation | null> }

export interface Light { sun: Vec3; sunColor: RGB; sky: RGB; bounce: RGB; warm: RGB; night: number }
export interface View { eye: Vec3; at: Vec3; fov: number; shift: readonly [number, number] }
/** Where things are: area lit from inside at night [x0,z0,x1,z1], and the edge fade [x,z,r0,r1]. */
export interface Stage { inside: readonly number[]; fade: readonly number[]; shadowRadius: number }

export class Renderer {
  private gl: WebGL2RenderingContext;
  private solid: Program; private shadow: Program; private fx: Program;
  private meshes = {} as Record<MeshName, { vbo: WebGLBuffer; ibo: WebGLBuffer; n: number }>;
  private quad: WebGLBuffer;
  private depth: WebGLTexture; private fbo: WebGLFramebuffer;
  private buffers = new Map<Batch, { vao: WebGLVertexArrayObject; vbo: WebGLBuffer; size: number }>();
  private vp: Mat4 = new Float32Array(16);

  /** Throws when the browser has no WebGL2, so the caller can show something else. */
  constructor(public canvas: HTMLCanvasElement, private stage: Stage) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl;
    this.solid = this.program(SOLID_VS, SOLID_FS);
    this.shadow = this.program(SHADOW_VS, SHADOW_FS);
    this.fx = this.program(FX_VS, FX_FS);
    for (const name of MESH_NAMES) {
      const m = MESHES[name]();
      this.meshes[name] = { vbo: this.buffer(gl.ARRAY_BUFFER, new Float32Array(m.v)), ibo: this.buffer(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(m.i)), n: m.i.length };
    }
    this.quad = this.buffer(gl.ARRAY_BUFFER, new Float32Array([-1, -1, -1, 1, 1, -1, 1, 1]));
    this.depth = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.depth);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
      [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    this.fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depth, 0);
    gl.enable(gl.DEPTH_TEST);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  private program(vs: string, fs: string): Program {
    const gl = this.gl, p = gl.createProgram()!;
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      gl.attachShader(p, s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`Shader: ${gl.getShaderInfoLog(s)}`);
      gl.deleteShader(s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`Program: ${gl.getProgramInfoLog(p)}`);
    return { gl: p, at: new Map() };
  }

  private buffer(target: number, data: BufferSource): WebGLBuffer {
    const b = this.gl.createBuffer()!;
    this.gl.bindBuffer(target, b);
    this.gl.bufferData(target, data, this.gl.STATIC_DRAW);
    return b;
  }

  private use(p: Program, uniforms: Uniforms): void {
    const gl = this.gl;
    gl.useProgram(p.gl);
    for (const [name, v] of Object.entries(uniforms)) {
      if (!p.at.has(name)) p.at.set(name, gl.getUniformLocation(p.gl, name));
      const at = p.at.get(name) ?? null;
      if (typeof v === "number") gl.uniform1f(at, v);
      else if (v.length === 16) gl.uniformMatrix4fv(at, false, v as Float32Array);
      else if (v.length === 4) gl.uniform4fv(at, v as number[]);
      else gl.uniform3fv(at, v as number[]);
    }
  }

  /** Sends a batch's instances to the GPU, creating its vertex array the first time. */
  private upload(batch: Batch, mesh: MeshName | "quad"): WebGLVertexArrayObject {
    const gl = this.gl;
    let b = this.buffers.get(batch);
    if (!b) {
      b = { vao: gl.createVertexArray()!, vbo: gl.createBuffer()!, size: 0 };
      this.buffers.set(batch, b);
      gl.bindVertexArray(b.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh === "quad" ? this.quad : this.meshes[mesh].vbo);
      gl.enableVertexAttribArray(0);
      if (mesh === "quad") gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      else {
        gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 28, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 16);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshes[mesh].ibo);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, b.vbo);
      for (let i = 0; i < 3; i++) {
        gl.enableVertexAttribArray(2 + i);
        gl.vertexAttribPointer(2 + i, 4, gl.FLOAT, false, FLOATS * 4, i * 16);
        gl.vertexAttribDivisor(2 + i, 1);
      }
      gl.bindVertexArray(null);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, b.vbo);
    if (b.size !== batch.data.length) {
      gl.bufferData(gl.ARRAY_BUFFER, batch.data, gl.DYNAMIC_DRAW);
      b.size = batch.data.length;
    } else gl.bufferSubData(gl.ARRAY_BUFFER, 0, batch.data, 0, batch.count * FLOATS);
    return b.vao;
  }

  private drawSolids(p: Program, groups: Group[]): void {
    const gl = this.gl;
    for (const name of MESH_NAMES) {
      this.use(p, { uRound: name === "box" ? 0.07 : 0 });
      for (const g of groups) if (g[name].count) {
        gl.bindVertexArray(this.buffers.get(g[name])!.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, this.meshes[name].n, gl.UNSIGNED_SHORT, 0, g[name].count);
      }
    }
  }

  /** `fresh` lists the groups whose instances changed since the last call. */
  render(groups: Group[], fresh: Group[], view: View, light: Light): void {
    const gl = this.gl, { width, height } = this.canvas, R = this.stage.shadowRadius;
    for (const g of fresh) {
      for (const name of MESH_NAMES) if (g[name].count) this.upload(g[name], name);
      if (g.fx.count) this.upload(g.fx, "quad");
    }
    const s = light.sun, [cx, cz] = this.stage.fade;
    const sunVP = mul(ortho(R, R, 1, 160), lookAt([cx + s[0] * 80, s[1] * 80, cz + s[2] * 80], [cx, 0, cz]));
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    this.use(this.shadow, { uVP: sunVP });
    this.drawSolids(this.shadow, groups);

    this.vp = mul(perspective(view.fov, width / Math.max(1, height), 4, 260, view.shift), lookAt(view.eye, view.at));
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.bindTexture(gl.TEXTURE_2D, this.depth);
    this.use(this.solid, { uVP: this.vp, uSunVP: sunVP, uSun: light.sun, uSunCol: light.sunColor, uSky: light.sky, uBounce: light.bounce,
      uWarm: light.warm, uNight: light.night, uInside: this.stage.inside, uFade: this.stage.fade });
    this.drawSolids(this.solid, groups);

    gl.depthMask(false);
    this.use(this.fx, { uVP: this.vp, uFade: this.stage.fade });
    for (const g of groups) if (g.fx.count) {
      gl.bindVertexArray(this.buffers.get(g.fx)!.vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, g.fx.count);
    }
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
  }

  /** World point to a 0..1 position in the picture (y down), or null behind the camera. */
  project(x: number, y: number, z: number): [number, number] | null {
    const m = this.vp, w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0) return null;
    return [0.5 + (m[0] * x + m[4] * y + m[8] * z + m[12]) / w / 2, 0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w / 2];
  }

  dispose(): void {
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}

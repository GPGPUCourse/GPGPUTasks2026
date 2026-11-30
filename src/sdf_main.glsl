#define ENABLE_PEBBLES 1

float saturate(float x) { return clamp(x, 0.0, 1.0); }
vec3 saturate(vec3 x) { return clamp(x, vec3(0), vec3(1)); }
struct Material {
  vec4 colorRoughness;
  vec4 properties;
  vec4 detail;
};

struct Settings {
  vec4 cameraPosition;
  vec4 cameraTarget;
  vec4 cameraUpFov;
  vec4 sunDirection;
  vec4 sunColorIntensity;
  vec4 ambientExposure;
  vec4 skyZenith;
  vec4 skyHorizon;
  vec4 tracing;
  vec4 shadows;
  uvec4 counts;
  vec4 quality;
};

const float pi = 3.14159265359;
const float loopDuration = 1951.0 / 60.0;
const float musicBeatsPerLoop = 64.0;
const float musicBeatOffset = .02812;
float musicPhase;
uint primaryObjectMask;

uint hashUint(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

float random(inout uint state) {
  state = hashUint(state + 0x9e3779b9u);
  return float(state >> 8) / 16777216.0;
}

float hash(vec3 p) {
  ivec3 cell = ivec3(floor(p));
  return float(hashUint(uint(cell.x) ^ hashUint(uint(cell.y)) ^ hashUint(uint(cell.z) + 6151u)) >> 8) / 16777216.0;
}

float noise(vec3 p) {
  vec3 cell = floor(p);
  vec3 f = fract(p);
  f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(mix(hash(cell), hash(cell + vec3(1, 0, 0)), f.x),
                   mix(hash(cell + vec3(0, 1, 0)), hash(cell + vec3(1, 1, 0)), f.x), f.y),
              mix(mix(hash(cell + vec3(0, 0, 1)), hash(cell + vec3(1, 0, 1)), f.x),
                   mix(hash(cell + vec3(0.0, 1.0, 1.0)), hash(cell + 1.0), f.x), f.y), f.z);
}

vec3 noise2Gradient(vec2 p, int layer) {
  ivec2 cell = ivec2(floor(p));
  vec2 t = fract(p);
  vec2 f = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  vec2 df = 30.0 * t * t * (t - 1.0) * (t - 1.0);
  uint z = hashUint(uint(layer) + 6151u);
  uint y0 = hashUint(uint(cell.y)) ^ z;
  uint y1 = hashUint(uint(cell.y + 1)) ^ z;
  float a = float(hashUint(uint(cell.x) ^ y0) >> 8) / 16777216.0;
  float b = float(hashUint(uint(cell.x + 1) ^ y0) >> 8) / 16777216.0;
  float c = float(hashUint(uint(cell.x) ^ y1) >> 8) / 16777216.0;
  float d = float(hashUint(uint(cell.x + 1) ^ y1) >> 8) / 16777216.0;
  return vec3(mix(mix(a, b, f.x), mix(c, d, f.x), f.y),
                mix(b - a, d - c, f.y) * df.x,
                mix(c - a, d - b, f.x) * df.y);
}

float fbm(vec3 p) {
  float v = 0.0;
  float amplitude = .5333;
  for (int i = 0; i < 4; ++i) {
    v += amplitude * noise(p);
    p = p * 2.03 + vec3(13.7, 8.1, 5.4);
    amplitude *= .5;
  }
  return v;
}

vec4 noiseGradient(vec3 p) {
  vec3 cell = floor(p);
  vec3 t = fract(p);
  vec3 f = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  vec3 df = 30.0 * t * t * (t - 1.0) * (t - 1.0);
  float a = hash(cell);
  float b = hash(cell + vec3(1, 0, 0));
  float c = hash(cell + vec3(0, 1, 0));
  float d = hash(cell + vec3(1, 1, 0));
  float e = hash(cell + vec3(0, 0, 1));
  float g = hash(cell + vec3(1, 0, 1));
  float h = hash(cell + vec3(0, 1, 1));
  float j = hash(cell + 1.0);
  float lower = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  float upper = mix(mix(e, g, f.x), mix(h, j, f.x), f.y);
  float dx = mix(mix(b - a, d - c, f.y), mix(g - e, j - h, f.y), f.z) * df.x;
  float dy = mix(mix(c - a, d - b, f.x), mix(h - e, j - g, f.x), f.z) * df.y;
  return vec4(mix(lower, upper, f.z), dx, dy, (upper - lower) * df.z);
}

vec3 surfaceBumpGradient(vec3 p, Material material, float footprint) {
  if (material.properties.z < .5) return vec3(0);
  float scale = material.detail.x;
  vec3 q = p * scale + material.properties.w;
  float grainFade = 1.0 - smoothstep(.002, .014, footprint * scale);
  float grainFrequency = material.properties.z < 1.5 ? 95.0 : 60.0;
  vec3 grain = vec3(0);
  if (grainFade > 0.0) grain = noiseGradient(q * grainFrequency).yzw * (grainFrequency * grainFade);
  if (material.properties.z < 1.5) {
    float detailWeight = 1.0 - smoothstep(.3, 1.2, footprint * scale * 15.0);
    vec3 broad = vec3(0);
    if (detailWeight > 0.0) broad = noiseGradient(q * 15.0).yzw * (4.5 * detailWeight);
    return (broad + grain * .7) * (.002 * scale);
  }
  vec3 gradient = vec3(0);
  float amplitude = .5333;
  float frequency = 8.0;
  vec3 samplePoint = q * frequency;
  for (int i = 0; i < 4; ++i) {
    float detailWeight = 1.0 - smoothstep(.25, 1.0, footprint * scale * frequency);
    if (detailWeight > 0.0) gradient += noiseGradient(samplePoint).yzw * (amplitude * frequency * detailWeight);
    samplePoint = samplePoint * 2.03 + vec3(13.7, 8.1, 5.4);
    frequency *= 2.03;
    amplitude *= .5;
  }
  return (gradient * .012 + grain * .002) * scale;
}

float sdBox(vec3 p, vec3 halfSize) {
  vec3 q = abs(p) - halfSize;
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

vec3 environmentSky(vec3 direction, Settings s) {
  float elevation = saturate(direction.y);
  vec3 color = mix(s.skyHorizon.xyz, s.skyZenith.xyz, pow(elevation, .38));
  float cosine = saturate(dot(direction, s.sunDirection.xyz));
  float angle = acos(min(cosine, .99999999));
  float disk = 1.0 - smoothstep(s.sunDirection.w * .9, s.sunDirection.w * 1.1, angle);
  float glow = .018 / (.003 + pow(angle, 1.8));
  return color * s.skyZenith.w + s.sunColorIntensity.xyz * s.sunColorIntensity.w * (disk * 30.0 + glow * .2);
}

vec3 displayColor(vec3 color, float exposure) {
  color *= exp2(exposure);
  vec3 a = color * (2.51 * color + .03);
  vec3 b = color * (2.43 * color + .59) + .14;
  color = saturate(a / b);
  return mix(12.92 * color, 1.055 * pow(color, vec3(1.0 / 2.4)) - .055, step(vec3(.0031308), color));
}

const int LANDSCAPE = 30;
const int RIDGES = 31;
const int BRICKS = 32;
const int CHIPS = 33;

struct Joint {
    mat4 world;
    mat4 inverseWorld;
    float scale;
};

struct Displacement {
    int operation;
    vec4 parameters;
    vec4 detail;
};

struct Field {
    float distance;
    uint material;
    float tone;
    float value;
    float bound;
    uint objectId;
};

Settings settings;
bool mummyActive;
float mummyReveal;
float mummyGroundZ;
float mummyGroundY;
float mummyGroundWeight;
bool ufoActive;
vec3 beamOrigin;
vec3 beamTarget;
float beamPower;
float hatchRadius;
float nightAmount;
float signAngle;
const float ufoRadius = 6.5;
const float ufoUndersideRadius = 5.3;
const float ufoCanopyRadius = 3.6;
Material materials[17];
vec3 torchPositions[2];
float torchIntensities[2];
Joint joints[16];

Field makeField(float value, float bound, uint material) {
    return Field(value / bound, material, 1.0, value, bound, 0u);
}

Field sphere(vec3 p, float radius, uint material) {
    return makeField(length(p) - radius, 1.0, material);
}

Field box(vec3 p, vec3 size, uint material) {
    return makeField(sdBox(p, size), 1.0, material);
}

Field plane(vec3 p, vec3 normal, float offset, uint material) {
    return makeField(dot(p, normalize(normal)) - offset, 1.0, material);
}

Field pyramid(vec3 p, float width, float height, uint material) {
    float slope = width / height;
    float value = max(-p.y, (max(abs(p.x), abs(p.z)) + slope * p.y - width) / sqrt(1.0 + slope * slope));
    return makeField(value, 1.0, material);
}

vec2 windCoordinates(vec2 p, float angle) {
    float c = cos(angle), s = sin(angle);
    return vec2(c * p.x + s * p.y, -s * p.x + c * p.y);
}

vec2 proceduralDisplacement(vec3 p, Displacement n) {
    float amplitude = n.parameters.x;
    float frequency = n.parameters.y;
    float value = 0.0;
    float slope = 0.0;
    vec2 q = windCoordinates(p.xz, n.parameters.z);
    q += vec2(n.detail.x * .731, n.detail.x * .413);
    if (n.operation == LANDSCAPE) {
        float k = 2.0 * pi / frequency;
        value = amplitude * (.65 * sin(q.x * k + .6 * sin(q.y * k * .7))
              + .25 * sin((q.x * .47 + q.y * .82) * k + 1.7)
              + .1 * sin(q.y * 1.9 * k + 3.1));
        slope = abs(amplitude * k) * 1.132;
    }
    if (n.operation == RIDGES) {
        float warp = n.parameters.w * (.45 * noise2Gradient(q * .65, 17).x + .35 * noise2Gradient(q * .21, 9).x);
        float phase = (q.x + warp) * (2.0 * pi / frequency) + 1.2 * sin(q.y * .12);
        float modulation = .6 + .4 * noise2Gradient(q * .9, 37).x;
        float wave = .5 + .5 * sin(phase);
        value = amplitude * (wave * wave * 2.0 - 1.0) * modulation;
        slope = abs(amplitude) * (1.3 * ((2.0 * pi / frequency) * (1.0 + abs(n.parameters.w) * .971) + .144) + .955);
    }
    if (n.operation == BRICKS) {
        float row = floor(p.y / n.parameters.z);
        float along = abs(p.x) > abs(p.z) ? p.z : p.x;
        float horizontal = fract(along / frequency + .5 * mod(row, 2.0));
        float vertical = fract(p.y / n.parameters.z);
        float edge = min(min(horizontal, 1.0 - horizontal) * frequency,
                         min(vertical, 1.0 - vertical) * n.parameters.z);
        float width = n.parameters.w;
        value = -amplitude * (1.0 - smoothstep(0.0, width, edge));
        slope = 1.5 * abs(amplitude) / width;
    }
    if (n.operation == CHIPS) {
        value = amplitude * (noise(p * frequency + n.detail.x) + .35 * noise(p * frequency * 3.7 + n.detail.x) - .675);
        slope = abs(amplitude * frequency) * 3.25 * 2.295;
    }
    return vec2(value, slope);
}

Field normalizedField(Field field) {
    field.value = field.distance;
    field.bound = 1.0;
    return field;
}

Field csgUnion(Field a, Field b) {
    if (a.distance <= b.distance) return normalizedField(a);
    return normalizedField(b);
}

Field csgIntersection(Field a, Field b) {
    if (a.distance >= b.distance) return normalizedField(a);
    return normalizedField(b);
}

Field csgDifference(Field a, Field b) {
    if (a.distance >= -b.distance) return normalizedField(a);
    return makeField(-b.distance, 1.0, a.material);
}

Field csgSmoothUnion(Field a, Field b, float k) {
    Field result = csgUnion(a, b);
    float h = max(k - abs(a.distance - b.distance), 0.0) / k;
    return makeField(min(a.distance, b.distance) - h * h * k * .25, 1.0, result.material);
}

Field displace(Field base, vec2 displacement, float maximumAmplitude) {
    float value = base.value - displacement.x;
    float bound = base.bound + displacement.y;
    Field result = makeField(value, bound, base.material);
    result.tone = base.tone;
    result.distance = max(result.distance, (base.value - maximumAmplitude) / base.bound);
    return result;
}

vec3 jointPoint(vec3 p, int parent, int joint) {
    if (joint < 0 || joint == parent) return p;
    vec4 world = vec4(p, 1);
    if (parent >= 0) world = joints[parent].world * world;
    return (joints[joint].inverseWorld * world).xyz;
}

Field jointField(Field field, int parent, int joint) {
    if (joint < 0 || joint == parent) return field;
    float scale = joints[joint].scale;
    if (parent >= 0) scale /= joints[parent].scale;
    field.distance *= scale;
    field.value *= scale;
    return field;
}

const Displacement landscape = Displacement(LANDSCAPE, vec4(3.4, 55, .25, 0), vec4(42, 0, 0, 0));
const Displacement ridges = Displacement(RIDGES, vec4(.06, .8, .25, 1.7), vec4(42, 0, 0, 0));
const Displacement bricks = Displacement(BRICKS, vec4(.09, 1.4, .76, .025), vec4(18, 0, 0, 0));
const Displacement chips = Displacement(CHIPS, vec4(.036, 4.2, 0, 0), vec4(18, 0, 0, 0));

float terrainHeight(vec2 p) {
    vec3 point = vec3(p.x, 0, p.y);
    return -.7 + proceduralDisplacement(point, landscape).x + proceduralDisplacement(point, ridges).x;
}

Field sandField(vec3 p) {
    Field base = plane(p, vec3(0, 1, 0), -.7, 0u);
    if (base.distance > 4.0) return makeField(base.distance - 3.46, 1.0, 0u);
    Field broad = displace(base, proceduralDisplacement(p, landscape), 3.4);
    return displace(broad, proceduralDisplacement(p, ridges), .06);
}

Field capsule(vec3 p, vec3 a, vec3 b, float radius, uint material) {
    vec3 offset = p - a;
    vec3 axis = b - a;
    float t = clamp(dot(offset, axis) / dot(axis, axis), 0.0, 1.0);
    return makeField(length(offset - axis * t) - radius, 1.0, material);
}

Field ellipsoid(vec3 p, vec3 radii, uint material) {
    return makeField((length(p / radii) - 1.0) * min(radii.x, min(radii.y, radii.z)), 1.0, material);
}

Field cone(vec3 p, float height, float radius, uint material) {
    vec2 q = vec2(length(p.xz), p.y);
    vec2 edge = vec2(-radius, height);
    vec2 relative = q - vec2(radius, 0);
    vec2 side = relative - edge * clamp(dot(relative, edge) / dot(edge, edge), 0.0, 1.0);
    vec2 cap = vec2(q.x - clamp(q.x, 0.0, radius), q.y);
    float signValue = max(q.y - height, max(-q.y, q.x * height + q.y * radius - radius * height));
    return makeField(sqrt(min(dot(side, side), dot(cap, cap))) * sign(signValue), 1.0, material);
}

Field necklace(vec3 p) {
    float centerZ = 1.3 + (p.y - 3.3) * (.55 / 2.7);
    vec2 radialPoint = vec2(p.x, p.z - centerZ);
    float radial = length(radialPoint);
    float angle = atan(radialPoint.y, radialPoint.x);
    float radius = 1.08 - .16 * (p.y - 4.0);
    float engraving = .012 * pow(.5 + .5 * cos(angle * 24.0), 8.0);
    float shell = abs(radial - radius + engraving) - .045;
    float band = abs(p.y - 4.65) - .6;
    Field collar = makeField(max(shell, band), 1.5, 4u);
    for (int row = 0; row < 3; ++row) {
        float y = 4.05 + float(row) * .6;
        float z = 1.3 + (y - 3.3) * (.55 / 2.7);
        float ringRadius = 1.08 - .16 * (y - 4.0);
        vec2 ringPoint = vec2(length(vec2(p.x, p.z - z)) - ringRadius, p.y - y);
        Field rim = makeField(length(ringPoint) - .06, 1.0, 4u);
        collar = csgUnion(collar, rim);
    }
    Field medallion = ellipsoid(p - vec3(0, 4.28, 2.6), vec3(.22, .3, .08), 4u);
    return csgUnion(collar, medallion);
}

Field unicorn(vec3 p) {
    Field body = ellipsoid(p - vec3(0, 2.1, -.45), vec3(1.5, 1.5, 2.8), 1u);
    Field chest = ellipsoid(p - vec3(0, 2.95, 1.35), vec3(1.1, 1.8, 1.35), 1u);
    Field neck = capsule(p, vec3(0, 3.3, 1.3), vec3(0, 6.0, 1.85), .8, 1u);
    Field head = ellipsoid(p - vec3(0, 6.4, 2.2), vec3(.72, 1.0, 1.0), 1u);
    Field muzzle = ellipsoid(p - vec3(0, 5.98, 3.18), vec3(.53, .57, 1.0), 1u);
    Field jaw = ellipsoid(p - vec3(0, 5.82, 2.5), vec3(.59, .59, .8), 1u);
    Field shape = csgSmoothUnion(csgSmoothUnion(body, chest, .45), neck, .35);
    shape = csgSmoothUnion(shape, head, .28);
    shape = csgSmoothUnion(shape, csgUnion(muzzle, jaw), .22);
    for (int side = -1; side <= 1; side += 2) {
        float x = float(side);
        Field upperLeg = capsule(p, vec3(x * .92, 2.55, 1.15), vec3(x * 1.05, .32, 2.1), .4, 1u);
        Field foldedLeg = capsule(p, vec3(x * 1.05, .32, 2.1), vec3(x * 1.05, .32, .65), .34, 1u);
        Field hoof = box(p - vec3(x * 1.05, .34, .55), vec3(.39, .36, .48), 1u);
        Field haunch = ellipsoid(p - vec3(x, 1.5, -1.95), vec3(.75, 1.0, 1.05), 1u);
        Field hindShin = capsule(p, vec3(x * 1.15, .32, -2.1), vec3(x * 1.25, .32, -1.05), .34, 1u);
        Field hindHoof = box(p - vec3(x * 1.17, .28, -.6), vec3(.38, .3, .44), 1u);
        haunch = csgSmoothUnion(haunch, hindShin, .12);
        haunch = csgUnion(haunch, hindHoof);
        shape = csgSmoothUnion(shape, upperLeg, .16);
        shape = csgUnion(shape, csgUnion(foldedLeg, csgUnion(hoof, haunch)));
        vec3 earPoint = p - vec3(x * .5, 7.05, 1.85);
        earPoint.x -= x * earPoint.y * .18;
        Field ear = ellipsoid(earPoint - vec3(0, .5, 0), vec3(.24, .85, .32), 1u);
        Field earHollow = ellipsoid(earPoint - vec3(0, .52, .24), vec3(.13, .57, .18), 1u);
        shape = csgUnion(shape, csgDifference(ear, earHollow));
        Field eye = ellipsoid(p - vec3(x * .66, 6.55, 2.58), vec3(.15, .12, .22), 1u);
        Field nostril = ellipsoid(p - vec3(x * .43, 6.03, 3.72), vec3(.15, .12, .19), 1u);
        shape = csgDifference(csgDifference(shape, eye), nostril);
        Field brow = capsule(p, vec3(x * .6, 6.78, 2.25), vec3(x * .64, 6.74, 2.72), .13, 1u);
        shape = csgUnion(shape, brow);
    }
    Field mouth = capsule(p, vec3(-.43, 5.75, 3.52), vec3(.43, 5.75, 3.52), .055, 1u);
    shape = csgDifference(shape, mouth);
    Field mane = capsule(p, vec3(0, 3.6, .6), vec3(0, 6.7, 1.2), .65, 1u);
    for (int lock = 0; lock < 5; ++lock) {
        float y = 3.9 + float(lock) * .48;
        Field strand = capsule(p, vec3(0, y + .5, .95), vec3(.38, y, .28 + float(lock) * .1), .22, 1u);
        mane = csgUnion(mane, strand);
    }
    Field tail = capsule(p, vec3(0, 1.45, -2.9), vec3(1.4, .75, -2.7), .27, 1u);
    tail = csgSmoothUnion(tail, capsule(p, vec3(1.4, .75, -2.7), vec3(1.6, .65, -1.4), .25, 1u), .12);
    Field horn = cone(p - vec3(0, 7.05, 2.65), 3.4, .36, 4u);
    Field hornBase = ellipsoid(p - vec3(0, 7.08, 2.65), vec3(.43, .15, .43), 4u);
    Field statue = csgUnion(shape, csgUnion(mane, tail));
    return csgUnion(statue, csgUnion(necklace(p), csgUnion(horn, hornBase)));
}

Field entranceStairs(vec3 p) {
    Field result = box(p - vec3(0, 3.0, 57.0), vec3(6, 5, 5), 1u);
    for (int step = 0; step < 20; ++step) {
        float height = 8.0 - float(step) * .5;
        float z = 62.0 + float(step) * 1.2;
        Field tread = box(p - vec3(0, (height - 3.0) * .5, z), vec3(6, (height + 3.0) * .5, .6), 1u);
        result = csgUnion(result, tread);
    }
    return result;
}

Field entranceGuardians(vec3 p, float distanceLimit) {
    vec3 local = p;
    local.x = abs(local.x) - 11.0;
    local.z -= 60.0;
    float bound = sdBox(local - vec3(0, 11.0, .5), vec3(3.8, 14.0, 8.5));
    if (bound > max(.25, distanceLimit)) return makeField(bound, 1.0, 1u);
    Field pedestal = box(local - vec3(0, 2.5, .5), vec3(3.4, 5.5, 8.0), 1u);
    Field rim = box(local - vec3(0, 7.8, .5), vec3(3.6, .3, 8.2), 1u);
    Field statue = unicorn((local - vec3(0, 8.1, 0)) / 1.5);
    statue.distance *= 1.5;
    statue.value *= 1.5;
    return csgUnion(csgUnion(pedestal, rim), statue);
}

Field pyramidField(vec3 p, float distanceLimit) {
    vec3 local = jointPoint(p, -1, 0);
    Field base = pyramid(local, 59.0, 75.0, 1u);
    float lowerBound = base.distance - .115;
    Field structure;
    if (lowerBound > max(.25, distanceLimit)) structure = makeField(lowerBound, 1.0, 1u);
    else {
        Field masonry = displace(base, proceduralDisplacement(local, bricks), .09);
        structure = displace(masonry, proceduralDisplacement(local, chips), .025);
    }
    Field passage = box(local - vec3(0, 12, 37), vec3(4, 4, 37), 1u);
    structure = csgDifference(structure, passage);
    float stairsBound = sdBox(local - vec3(0, 2.5, 68.0), vec3(6, 5.5, 18.0));
    Field stairs;
    if (stairsBound > max(.25, distanceLimit)) stairs = makeField(stairsBound, 1.0, 1u);
    else stairs = entranceStairs(local);
    Field architecture = csgUnion(structure, stairs);
    Field guardians = entranceGuardians(local, min(distanceLimit, architecture.distance));
    return jointField(csgUnion(architecture, guardians), -1, 0);
}

Field pebbleField(vec3 p, float distanceLimit) {
    float spacing = 3.0;
    float maximum = .8;
    float extent = 450.0;
    float region = max(abs(p.x), abs(p.z)) - extent - maximum;
    float upperBound = p.y + .7 - 3.4 - .06 - maximum;
    if (upperBound > .25 || region > spacing) return makeField(max(upperBound, region), 1.0, 1u);
    Field result = makeField(min(spacing * 1.2 - maximum, distanceLimit), 1.0, 1u);
    vec2 cell = floor(p.xz / spacing);
    for (int z = -1; z <= 1; ++z) for (int x = -1; x <= 1; ++x) {
        vec2 id = cell + vec2(x, z);
        vec2 cellOffset = abs(p.xz - (id + .5) * spacing) - spacing * .3;
        if (length(max(cellOffset, vec2(0))) - maximum >= result.distance) continue;
        float seed = 42.0;
        float occupancy = hash(vec3(id, seed + 91.0));
        if (occupancy > .4) continue;
        vec2 center = (id + vec2(.2 + .6 * hash(vec3(id, seed + 17.0)), .2 + .6 * hash(vec3(id, seed + 36.0)))) * spacing;
        if (max(abs(center.x), abs(center.y)) > extent) continue;
        float radius = mix(.05, maximum, pow(hash(vec3(id, seed + 7.0)), 8.0));
        if (length(p.xz - center) - radius >= result.distance) continue;
        vec3 local = p - vec3(center.x, terrainHeight(center) + radius * .18, center.y);
        local.xz = windCoordinates(local.xz, occupancy * 73.0);
        vec3 radii = radius * vec3(1, .55, .72);
        float k0 = length(local / radii);
        float k1 = length(local / (radii * radii));
        float stone = k0 < 1e-5 ? -radii.y : k0 * (k0 - 1.0) / max(k1, 1e-6);
        float angular = sdBox(local, radii * .75) - radius * .12;
        angular = max(angular, (dot(abs(local), vec3(1)) - dot(radii, vec3(.64))) * .57735);
        float value = mix(stone, angular, .9);
        if (value < result.distance) {
            result = makeField(value, 1.0, 1u);
            result.tone = .6 + occupancy;
        }
    }
    return result;
}

vec3 torchLocalPosition(int index) {
    float side = index == 0 ? -1.0 : 1.0;
    return vec3(side * 4.8, 13.7, 55.0);
}

Field torchField(vec3 p, float distanceLimit) {
    vec3 local = jointPoint(p, -1, 0);
    Field result = makeField(1e9, 1.0, 3u);
    for (int index = 0; index < 2; ++index) {
        vec3 flameCenter = torchLocalPosition(index);
        float bound = sdBox(local - flameCenter + vec3(0, 1.5, 1.8), vec3(.9, 3.0, 2.8));
        if (bound > max(.15, distanceLimit)) {
            result = csgUnion(result, makeField(bound, 1.0, 3u));
            continue;
        }
        vec3 anchor = vec3(flameCenter.x, 10.5, 51.0);
        vec3 tip = flameCenter - vec3(0, 1, 0);
        Field handle = capsule(local, anchor, tip, .17, 3u);
        Field bowl = ellipsoid(local - tip, vec3(.5, .28, .5), 3u);
        vec3 flamePoint = local - flameCenter;
        float flicker = sin(iTime * 8.0 + float(index) * 2.3);
        flamePoint.x += .13 * sin(iTime * 7.0 + flamePoint.y * 3.0 + float(index));
        flamePoint.z += .09 * sin(iTime * 9.0 + flamePoint.y * 4.0);
        Field flame = ellipsoid(flamePoint, vec3(.38, .95 + .12 * flicker, .38), 2u);
        flame.distance /= 1.6;
        flame.bound *= 1.6;
        result = csgUnion(result, csgUnion(csgUnion(handle, bowl), flame));
    }
    return jointField(result, -1, 0);
}

Field wrappedCloth(Field shape, vec3 p) {
    float amplitude = .018;
    if (shape.distance > .2) return makeField(shape.distance - amplitude, 1.0, 5u);
    float angle = atan(p.z, p.x);
    float phase = p.y * 25.0 + angle * 1.5 + .35 * sin(p.x * 3.0);
    return displace(shape, vec2(amplitude * cos(phase), .55), amplitude);
}

Field clipAtUfoHatch(Field field, vec3 p) {
    if (!ufoActive) return field;
    vec3 local = jointPoint(p, -1, 3);
    Field openingPlane = makeField(local.y + 1.25, 1.0, field.material);
    return csgIntersection(field, openingPlane);
}

float stairSurfaceHeight(float z) {
    float step = clamp(floor((z - 61.4) / 1.2), 0.0, 19.0);
    return 8.0 - step * .5;
}

Field mummyField(vec3 p, float distanceLimit) {
    vec3 local = jointPoint(p, -1, 1);
    float bound = sdBox(local - vec3(0, 2.5, .5), vec3(2.5, 2.8, 2.7));
    if (bound * joints[1].scale > max(.15, distanceLimit)) return jointField(makeField(bound, 1.0, 5u), -1, 1);
    float beat = musicPhase;
    float shoulderRock = .18 * sin(beat);
    Field limbs = makeField(1e9, 1.0, 5u);
    for (int side = -1; side <= 1; side += 2) {
        float x = float(side);
        float stride = x * sin(beat);
        float armSwing = sin(beat + x * pi * .5);
        float lift = max(stride, 0.0);
        vec3 hip = vec3(x * .63, 1.35, 0);
        vec3 knee = vec3(x * (.68 + .12 * lift), .75 + .2 * lift, -.1 + .3 * stride);
        vec3 ankle = vec3(x * .7, .2 + .28 * lift, .32 * stride);
        float footHeight = stairSurfaceHeight(mummyGroundZ + ankle.z * 1.15);
        ankle.y += (footHeight - mummyGroundY) * mummyGroundWeight / 1.15;
        Field leg = csgUnion(capsule(local, hip, knee, .15, 5u), capsule(local, knee, ankle, .13, 5u));
        Field foot = ellipsoid(local - ankle - vec3(0, -.02, .17), vec3(.25, .19, .43), 5u);
        float shoulderHeight = 2.75 + x * shoulderRock;
        vec3 shoulder = vec3(x * 1.35, shoulderHeight, .05);
        vec3 elbow = vec3(x * (1.7 + .1 * armSwing), shoulderHeight - .3, 1.1);
        vec3 wrist = vec3(x * 1.45, shoulderHeight - .2 + .14 * sin(beat * 2.0), 2.0);
        Field upperArm = capsule(local, shoulder, elbow, .16, 5u);
        Field forearm = capsule(local, elbow, wrist, .13, 5u);
        Field palm = ellipsoid(local - wrist, vec3(.24, .15, .3), 5u);
        Field arm = csgSmoothUnion(upperArm, forearm, .09);
        arm = csgUnion(arm, palm);
        for (int finger = -1; finger <= 1; ++finger) {
            vec3 start = wrist + vec3(float(finger) * .14, -.02, .2);
            vec3 knuckle = start + vec3(0, -.1, .25);
            vec3 tip = knuckle + vec3(0, -.16, .08);
            Field digit = csgUnion(capsule(local, start, knuckle, .065, 5u), capsule(local, knuckle, tip, .06, 5u));
            arm = csgUnion(arm, digit);
        }
        limbs = csgUnion(limbs, csgUnion(csgUnion(leg, foot), arm));
    }
    limbs = wrappedCloth(limbs, local);
    vec3 bodyPoint = jointPoint(local, 1, 2);
    Field body = ellipsoid(bodyPoint, vec3(1.48, 1.75, 1.0), 5u);
    body = wrappedCloth(body, bodyPoint);
    Field socket = sphere(bodyPoint - vec3(0, .65, .67), 1.02, 5u);
    body = csgDifference(body, socket);
    float mouthHeight = .54 + .06 * (.5 + .5 * sin(beat * 2.0));
    Field mouthOpening = ellipsoid(bodyPoint - vec3(0, -.85, .65), vec3(.77, mouthHeight, .9), 9u);
    Field face = csgDifference(body, mouthOpening);
    if (-mouthOpening.distance > body.distance) face.material = 9u;
    Field tongue = ellipsoid(bodyPoint - vec3(0, -1.3, .24), vec3(.36, .12, .3), 10u);
    face = csgUnion(face, tongue);
    for (int tooth = -2; tooth <= 2; ++tooth) {
        float x = float(tooth) * .22;
        float depth = .74 - .08 * pow(abs(x) / .5, 2.0);
        float cavitySection = sqrt(max(1.0 - x * x / (.77 * .77)
                                      - (depth - .65) * (depth - .65) / (.9 * .9), 0.0));
        float upperRoot = -.85 + mouthHeight * cavitySection + .025;
        float lowerRoot = -.85 - mouthHeight * cavitySection - .025;
        vec3 upperPoint = bodyPoint - vec3(x, upperRoot, depth);
        upperPoint.y = -upperPoint.y;
        vec3 lowerPoint = bodyPoint - vec3(x, lowerRoot, depth);
        Field upperTooth = cone(upperPoint, .32, .095, 6u);
        Field lowerTooth = cone(lowerPoint, .24, .085, 6u);
        face = csgUnion(face, csgUnion(upperTooth, lowerTooth));
    }
    Field sclera = sphere(bodyPoint - vec3(0, .65, .67), .97, 6u);
    Field iris = ellipsoid(bodyPoint - vec3(0, .65, 1.51), vec3(.48, .48, .15), 7u);
    Field pupil = ellipsoid(bodyPoint - vec3(0, .65, 1.645), vec3(.25, .25, .055), 8u);
    face = csgUnion(face, csgUnion(sclera, csgUnion(iris, pupil)));
    face = jointField(face, 1, 2);
    return clipAtUfoHatch(jointField(csgUnion(limbs, face), -1, 1), p);
}

Field ufoField(vec3 p, float distanceLimit) {
    vec3 local = jointPoint(p, -1, 3);
    float bound = sdBox(local - vec3(0, 1.4, 0), vec3(7.2, 4.5, 7.2));
    if (bound > max(.15, distanceLimit)) return makeField(bound, 1.0, 11u);
    Field deck = ellipsoid(local - vec3(0, -.25, 0), vec3(ufoRadius, .65, ufoRadius), 11u);
    Field underside = ellipsoid(local - vec3(0, -.65, 0), vec3(ufoUndersideRadius, .7, ufoUndersideRadius), 11u);
    Field canopy = ellipsoid(local - vec3(0, .3, 0), vec3(ufoCanopyRadius, 2.1, ufoCanopyRadius), 11u);
    canopy = csgIntersection(canopy, plane(local, vec3(0, -1, 0), -.1, 11u));
    vec2 rimPoint = vec2(length(local.xz) - ufoRadius, local.y + .25);
    Field rim = makeField(length(rimPoint) - .11, 1.0, 12u);
    vec2 hatchRimPoint = vec2(length(local.xz) - hatchRadius, local.y + 1.25);
    Field emitter = makeField(length(hatchRimPoint) - .11, 1.0, 12u);
    Field lowerHull = csgUnion(deck, underside);
    Field hatch = makeField(max(length(local.xz) - hatchRadius, abs(local.y + .35) - 1.4), 1.0, 11u);
    if (hatchRadius > .001) lowerHull = csgDifference(lowerHull, hatch);
    Field hull = csgUnion(lowerHull, canopy);
    hull = csgUnion(hull, rim);
    if (hatchRadius > .01) hull = csgUnion(hull, emitter);
    return jointField(hull, -1, 3);
}

vec3 signBoardPoint(vec3 local) {
    vec2 pivot = vec2(-1.05, 2.1);
    local.xy = windCoordinates(local.xy - pivot, signAngle) + pivot;
    return local;
}

Field dangerSignField(vec3 p, float distanceLimit) {
    vec3 local = jointPoint(p, -1, 4);
    float bound = sdBox(local - vec3(0, 1.3, .1), vec3(2.4, 1.6, .4));
    if (bound > max(.1, distanceLimit)) return makeField(bound, 1.0, 13u);
    Field post = box(local - vec3(0, 1.15, -.08), vec3(.085, 1.25, .085), 13u);
    Field crossbar = box(local - vec3(0, 1.8, -.06), vec3(1.65, .085, .09), 13u);
    vec3 board = signBoardPoint(local);
    Field plank = box(board - vec3(0, 1.8, .12), vec3(1.35, .5, .1), 13u);
    Field paint = box(board - vec3(0, 1.8, .228), vec3(1.32, .47, .012), 14u);
    return jointField(csgUnion(csgUnion(post, crossbar), csgUnion(plank, paint)), -1, 4);
}

float textStroke(vec2 p, vec2 a, vec2 b) {
    vec2 axis = b - a;
    return length(p - a - axis * clamp(dot(p - a, axis) / dot(axis, axis), 0.0, 1.0));
}

float dangerText(vec2 p) {
    vec2 textPoint = (p - vec2(-.946, 1.58)) / .44;
    int letter = int(floor(textPoint.x / .75));
    if (letter < 0 || letter > 5) return 1.0;
    vec2 q = vec2(textPoint.x - float(letter) * .75, textPoint.y);
    float d = 1e3;
    if (letter == 0) {
        d = textStroke(q, vec2(0, 0), vec2(0, 1));
        d = min(d, textStroke(q, vec2(0, 1), vec2(.35, 1)));
        d = min(d, textStroke(q, vec2(.35, 1), vec2(.55, .8)));
        d = min(d, textStroke(q, vec2(.55, .8), vec2(.55, .2)));
        d = min(d, textStroke(q, vec2(.55, .2), vec2(.35, 0)));
        d = min(d, textStroke(q, vec2(.35, 0), vec2(0, 0)));
    } else if (letter == 1) {
        d = textStroke(q, vec2(0, 0), vec2(.275, 1));
        d = min(d, textStroke(q, vec2(.275, 1), vec2(.55, 0)));
        d = min(d, textStroke(q, vec2(.13, .45), vec2(.42, .45)));
    } else if (letter == 2) {
        d = textStroke(q, vec2(0, 0), vec2(0, 1));
        d = min(d, textStroke(q, vec2(0, 1), vec2(.55, 0)));
        d = min(d, textStroke(q, vec2(.55, 0), vec2(.55, 1)));
    } else if (letter == 3) {
        d = textStroke(q, vec2(.55, .85), vec2(.4, 1));
        d = min(d, textStroke(q, vec2(.4, 1), vec2(.15, 1)));
        d = min(d, textStroke(q, vec2(.15, 1), vec2(0, .8)));
        d = min(d, textStroke(q, vec2(0, .8), vec2(0, .2)));
        d = min(d, textStroke(q, vec2(0, .2), vec2(.15, 0)));
        d = min(d, textStroke(q, vec2(.15, 0), vec2(.4, 0)));
        d = min(d, textStroke(q, vec2(.4, 0), vec2(.55, .2)));
        d = min(d, textStroke(q, vec2(.55, .2), vec2(.55, .48)));
        d = min(d, textStroke(q, vec2(.55, .48), vec2(.3, .48)));
    } else if (letter == 4) {
        d = textStroke(q, vec2(0, 0), vec2(0, 1));
        d = min(d, textStroke(q, vec2(0, 1), vec2(.55, 1)));
        d = min(d, textStroke(q, vec2(0, .5), vec2(.45, .5)));
        d = min(d, textStroke(q, vec2(0, 0), vec2(.55, 0)));
    } else {
        d = textStroke(q, vec2(0, 0), vec2(0, 1));
        d = min(d, textStroke(q, vec2(0, 1), vec2(.4, 1)));
        d = min(d, textStroke(q, vec2(.4, 1), vec2(.55, .85)));
        d = min(d, textStroke(q, vec2(.55, .85), vec2(.55, .65)));
        d = min(d, textStroke(q, vec2(.55, .65), vec2(.4, .5)));
        d = min(d, textStroke(q, vec2(.4, .5), vec2(0, .5)));
        d = min(d, textStroke(q, vec2(.28, .5), vec2(.58, 0)));
    }
    return (d - .045) * .44;
}

vec3 buriedSaucerPoint(vec3 p) {
    float ground = terrainHeight(vec2(34, -58));
    vec3 local = (p - vec3(34, ground - .2, -58)) / 1.3;
    local.xy = vec2(.928 * local.x + .372 * local.y, -.372 * local.x + .928 * local.y);
    local.xz = windCoordinates(local.xz, -.35);
    return local;
}

Field crashedSaucerField(vec3 p, float distanceLimit) {
    float bound = sdBox(p - vec3(34, 2, -58), vec3(19, 11, 17));
    if (bound > max(.25, distanceLimit)) return makeField(bound, 1.0, 15u);
    vec3 local = buriedSaucerPoint(p);
    Field deck = ellipsoid(local, vec3(11, .85, 8), 15u);
    Field underside = ellipsoid(local + vec3(0, .65, 0), vec3(9.3, .6, 6.7), 15u);
    Field canopy = ellipsoid(local - vec3(0, .8, 0), vec3(4.4, 2.5, 3.5), 15u);
    vec2 rim = vec2((length(local.xz / vec2(11, 8)) - 1.0) * 8.0, local.y + .15);
    Field edge = makeField(length(rim) - .17, 1.5, 15u);
    Field hull = csgUnion(csgUnion(deck, underside), csgUnion(canopy, edge));
    hull.distance *= 1.3;
    hull.value *= 1.3;
    return hull;
}

Field objectField(Field field, uint objectId) {
    field.objectId = objectId;
    return field;
}

Field sceneField(vec3 p) {
    Field scene = makeField(1e9, 1.0, 0u);
    if ((primaryObjectMask & 1u) != 0u) {
        scene = objectField(sandField(p), 1u);
#if ENABLE_PEBBLES
        scene = csgUnion(scene, objectField(pebbleField(p, scene.distance), 2u));
#endif
    }
    if ((primaryObjectMask & 32u) != 0u)
        scene = csgUnion(scene, objectField(crashedSaucerField(p, scene.distance), 8u));
    if ((primaryObjectMask & 2u) != 0u) {
        scene = csgUnion(scene, objectField(pyramidField(p, scene.distance), 3u));
        scene = csgUnion(scene, objectField(torchField(p, scene.distance), 4u));
    }
    if ((primaryObjectMask & 4u) != 0u)
        scene = csgUnion(scene, objectField(dangerSignField(p, scene.distance), 5u));
    if ((primaryObjectMask & 8u) != 0u)
        scene = csgUnion(scene, objectField(mummyField(p, scene.distance), 6u));
    if ((primaryObjectMask & 16u) != 0u)
        scene = csgUnion(scene, objectField(ufoField(p, scene.distance), 7u));
    return scene;
}

float sceneShadowDistance(vec3 p) {
    Field ground = sandField(p);
    ground = csgUnion(ground, crashedSaucerField(p, ground.distance));
#if ENABLE_PEBBLES
    ground = csgUnion(ground, pebbleField(p, ground.distance));
#endif
    Field scene = csgUnion(ground, pyramidField(p, ground.distance));
    scene = csgUnion(scene, dangerSignField(p, scene.distance));
    if (mummyActive) {
        vec3 local = jointPoint(p, -1, 1);
        vec3 bodyPoint = jointPoint(local, 1, 2);
        Field body = ellipsoid(bodyPoint, vec3(1.48, 1.75, 1.0), 5u);
        Field eye = sphere(bodyPoint - vec3(0, .65, .67), .97, 6u);
        scene = csgUnion(scene, clipAtUfoHatch(jointField(csgUnion(body, eye), -1, 1), p));
    }
    if (ufoActive) {
        vec3 local = jointPoint(p, -1, 3);
        Field deck = ellipsoid(local - vec3(0, -.25, 0), vec3(ufoRadius, .65, ufoRadius), 11u);
        Field rear = ellipsoid(local - vec3(0, .3, 0), vec3(ufoCanopyRadius, 2.1, ufoCanopyRadius), 11u);
        rear = csgIntersection(rear, plane(local, vec3(0, -1, 0), -.1, 11u));
        Field hatch = makeField(max(length(local.xz) - hatchRadius, abs(local.y + .35) - 1.4), 1.0, 11u);
        if (hatchRadius > .001) deck = csgDifference(deck, hatch);
        Field hull = csgUnion(deck, rear);
        scene = csgUnion(scene, jointField(hull, -1, 3));
    }
    return scene.distance;
}

float sceneDistance(vec3 p) { return sceneField(p).distance; }

float sceneSkyDistance(vec3 p) {
    Field ground = plane(p, vec3(0, 1, 0), -.7, 0u);
    ground = displace(ground, proceduralDisplacement(p, landscape), 3.4);
    vec3 local = jointPoint(p, -1, 0);
    Field structure = pyramid(local, 59.0, 75.0, 1u);
    Field passage = box(local - vec3(0, 12, 37), vec3(4, 4, 37), 1u);
    structure = jointField(csgDifference(structure, passage), -1, 0);
    return min(ground.distance, structure.distance);
}

float objectSurfaceDistance(vec3 p, uint objectId) {
    if (objectId == 1u) return sandField(p).distance;
    if (objectId == 2u) return pebbleField(p, .5).distance;
    if (objectId == 3u) return pyramidField(p, .5).distance;
    if (objectId == 4u) return torchField(p, .5).distance;
    if (objectId == 5u) return dangerSignField(p, .5).distance;
    if (objectId == 6u) return mummyField(p, .5).distance;
    if (objectId == 7u) return ufoField(p, .5).distance;
    if (objectId == 8u) return crashedSaucerField(p, .5).distance;
    return sceneDistance(p);
}

vec3 normalAt(vec3 p, float e, Field field) {
    float offsetScale = e * .577350269;
    vec3 normal = vec3(0);
    int sampleCount = int(min(iResolution.x, 4.0));
    for (int sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
        vec3 offset;
        if (sampleIndex == 0) offset = vec3(1, -1, -1);
        else if (sampleIndex == 1) offset = vec3(-1, -1, 1);
        else if (sampleIndex == 2) offset = vec3(-1, 1, -1);
        else offset = vec3(1, 1, 1);
        normal += offset * objectSurfaceDistance(p + offset * offsetScale, field.objectId);
    }
    return normalize(normal);
}

void setJoint(int index, int parent, vec3 translation, vec3 rotation, float scale) {
    vec3 c = cos(rotation), s = sin(rotation);
    mat4 rx = mat4(1,0,0,0, 0,c.x,s.x,0, 0,-s.x,c.x,0, 0,0,0,1);
    mat4 ry = mat4(c.y,0,-s.y,0, 0,1,0,0, s.y,0,c.y,0, 0,0,0,1);
    mat4 rz = mat4(c.z,s.z,0,0, -s.z,c.z,0,0, 0,0,1,0, 0,0,0,1);
    mat4 transform = rz * ry * rx;
    transform[0] *= scale;
    transform[1] *= scale;
    transform[2] *= scale;
    transform[3] = vec4(translation, 1);
    if (parent >= 0) transform = joints[parent].world * transform;
    joints[index].world = transform;
    joints[index].inverseWorld = inverse(transform);
    joints[index].scale = scale * (parent >= 0 ? joints[parent].scale : 1.0);
}
vec3 starField(vec3 direction) {
  vec2 coordinates = vec2(atan(direction.z, direction.x) / (2.0 * pi) + .5,
                          asin(clamp(direction.y, -1.0, 1.0)) / pi + .5);
  vec2 grid = coordinates * vec2(900, 450);
  vec2 cell = floor(grid);
  float selector = hash(vec3(cell, 173));
  if (selector < .975) return vec3(0);
  vec2 center = vec2(hash(vec3(cell, 37)), hash(vec3(cell, 89))) * .7 + .15;
  float radius = mix(.09, .2, hash(vec3(cell, 53)));
  float brightness = (1.0 - smoothstep(radius * .25, radius, length(fract(grid) - center)))
                   * mix(.6, 3.0, hash(vec3(cell, 101)));
  vec3 color = mix(vec3(.65, .8, 1), vec3(1, .86, .65), hash(vec3(cell, 211)));
  return color * brightness * smoothstep(0.0, .12, direction.y);
}

vec3 sky(vec3 direction) {
  vec3 background = environmentSky(direction, settings);
  if (nightAmount <= 0.0) return background;
  return background + starField(direction) * nightAmount * nightAmount * nightAmount;
}

float softShadow(vec3 p, vec3 normal) {
  Settings s = settings;
  float bias = s.shadows.x;
  vec3 origin = p + normal * bias;
  float t = bias * 2.0;
  float visibility = 1.0;
  for (int i = 0; i < int(s.quality.x); ++i) {
    if (t >= s.shadows.y) return saturate(visibility);
    float d = sceneShadowDistance(origin + t * s.sunDirection.xyz);
    if (d < s.tracing.y * .4) return 0.0;
    visibility = min(visibility, s.shadows.z * d / t);
    if (visibility < .003) return 0.0;
    t += max(d * .9, bias * .5);
  }
  return 0.0;
}

float skyRayVisibility(vec3 origin, vec3 direction) {
  float t = settings.shadows.x * 2.0;
  for (int step = 0; step < 128; ++step) {
    if (t >= settings.shadows.y) return 1.0;
    float distanceToScene = sceneSkyDistance(origin + direction * t);
    if (distanceToScene < settings.tracing.y) return 0.0;
    t += max(distanceToScene * .9, settings.shadows.x * .5);
  }
  return 0.0;
}

float skyVisibility(vec3 p, vec3 normal) {
  vec3 reference = abs(normal.y) < .95 ? vec3(0, 1, 0) : vec3(1, 0, 0);
  vec3 tangent = normalize(cross(reference, normal));
  vec3 bitangent = cross(normal, tangent);
  vec3 origin = p + normal * settings.shadows.x;
  float visibility = skyRayVisibility(origin, normal);
  visibility += skyRayVisibility(origin, normalize(normal + tangent));
  visibility += skyRayVisibility(origin, normalize(normal - tangent));
  visibility += skyRayVisibility(origin, normalize(normal + bitangent));
  visibility += skyRayVisibility(origin, normalize(normal - bitangent));
  return visibility * .2;
}

vec3 hazeColor(vec3 direction) {
  float elevation = saturate(direction.y);
  return mix(settings.skyHorizon.xyz, settings.skyZenith.xyz, pow(elevation, .38)) * settings.skyZenith.w;
}

vec3 applyFog(vec3 color, vec3 origin, vec3 direction, float distanceToSurface) {
  const int sampleCount = 12;
  float segmentLength = distanceToSurface / float(sampleCount);
  float segmentTransmission = exp(-settings.skyHorizon.w * segmentLength);
  float transmission = 1.0;
  float scattering = 0.0;
  for (int sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
    float distanceAlongRay = (float(sampleIndex) + .5) * segmentLength;
    vec3 point = origin + direction * distanceAlongRay;
    vec3 local = jointPoint(point, -1, 0);
    float enclosure = smoothstep(0.0, .8, -pyramid(local, 59.0, 75.0, 1u).distance);
    scattering += transmission * (1.0 - segmentTransmission) * (1.0 - enclosure);
    transmission *= segmentTransmission;
  }
  return color * transmission + hazeColor(direction) * scattering;
}

float ambientOcclusion(vec3 p, vec3 normal) {
  Settings s = settings;
  float occlusion = 0.0;
  float weight = 1.0;
  for (int i = 1; i <= int(s.quality.y); ++i) {
    float t = s.tracing.z * float(i * i) / (s.quality.y * s.quality.y);
    float d = sceneShadowDistance(p + normal * t);
    occlusion += max(t - d, 0.0) / t * weight;
    weight *= .55;
  }
  return saturate(1.0 - occlusion * s.tracing.w * .6);
}

vec3 evaluateLight(vec3 base, float roughness, float metallic, vec3 n, vec3 view, vec3 light) {
  float noL = saturate(dot(n, light));
  float noV = max(dot(n, view), .001);
  vec3 halfVector = normalize(light + view);
  float noH = saturate(dot(n, halfVector));
  float voH = saturate(dot(view, halfVector));
  float alpha = roughness * roughness;
  float alpha2 = alpha * alpha;
  float denominator = noH * noH * (alpha2 - 1.0) + 1.0;
  float distribution = alpha2 / (pi * denominator * denominator);
  float geometryV = 2.0 * noV / (noV + sqrt(alpha2 + (1.0 - alpha2) * noV * noV));
  float geometryL = 2.0 * noL / max(noL + sqrt(alpha2 + (1.0 - alpha2) * noL * noL), .0001);
  vec3 f0 = mix(vec3(.04), base, metallic);
  vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - voH, 5.0);
  vec3 diffuse = (1.0 - fresnel) * (1.0 - metallic) * base / pi;
  vec3 specular = fresnel * distribution * geometryV * geometryL / max(4.0 * noV * noL, .001);
  return (diffuse + specular) * noL;
}

float pointLightVisibility(vec3 p, vec3 normal, vec3 lightPosition) {
  vec3 origin = p + normal * settings.shadows.x;
  vec3 delta = lightPosition - origin;
  float lightDistance = length(delta);
  vec3 direction = delta / lightDistance;
  float t = settings.shadows.x * 2.0;
  for (int step = 0; step < 192; ++step) {
    if (t >= lightDistance - 1.1) return 1.0;
    float distanceToScene = sceneShadowDistance(origin + direction * t);
    if (distanceToScene < settings.tracing.y) return 0.0;
    t += max(distanceToScene * .9, settings.shadows.x * .5);
  }
  return 0.0;
}

vec3 torchLighting(vec3 p, vec3 normal, vec3 n, vec3 view, vec3 base, float roughness, float metallic) {
  vec3 lighting = vec3(0);
  for (int index = 0; index < 2; ++index) {
    vec3 delta = torchPositions[index] - p;
    float distanceSquared = dot(delta, delta);
    if (distanceSquared > 1600.0) continue;
    vec3 direction = normalize(delta);
    if (dot(n, direction) <= 0.0) continue;
    float visibility = pointLightVisibility(p, normal, torchPositions[index]);
    float attenuation = 1.0 - smoothstep(900.0, 1600.0, distanceSquared);
    vec3 radiance = vec3(1.0, .32, .065) * torchIntensities[index] * attenuation / (1.0 + distanceSquared);
    lighting += evaluateLight(base, roughness, metallic, n, view, direction) * radiance * visibility;
  }
  return lighting;
}

vec3 torchBounceLighting(vec3 p, vec3 base) {
  vec3 bounce = vec3(0);
  for (int index = 0; index < 2; ++index) {
    vec3 delta = torchPositions[index] - p;
    float distanceSquared = dot(delta, delta);
    bounce += base * vec3(1.0, .5, .2) * torchIntensities[index] * .12 / (pi * (4.0 + distanceSquared));
  }
  return bounce;
}

vec3 ufoSpotLighting(vec3 p, vec3 normal, vec3 n, vec3 view, vec3 base, float roughness, float metallic) {
  if (beamPower <= 0.0) return vec3(0);
  vec3 delta = beamOrigin - p;
  float distanceSquared = dot(delta, delta);
  vec3 direction = normalize(delta);
  vec3 axis = normalize(beamTarget - beamOrigin);
  float coneWeight = smoothstep(.96, .995, dot(-direction, axis));
  if (coneWeight <= 0.0 || dot(n, direction) <= 0.0) return vec3(0);
  float visibility = pointLightVisibility(p, normal, beamOrigin);
  vec3 radiance = vec3(.4, .8, 1.0) * 1400.0 * beamPower * coneWeight / (4.0 + distanceSquared);
  return evaluateLight(base, roughness, metallic, n, view, direction) * radiance * visibility;
}

vec3 applyTractorBeam(vec3 color, vec3 origin, vec3 direction, float distanceToSurface) {
  if (beamPower <= 0.0) return color;
  vec3 minimum = min(beamOrigin, beamTarget) - vec3(3.5, 0, 3.5);
  vec3 maximum = max(beamOrigin, beamTarget) + vec3(3.5, 0, 3.5);
  vec3 inverseDirection = 1.0 / (direction + vec3(1e-6));
  vec3 a = (minimum - origin) * inverseDirection;
  vec3 b = (maximum - origin) * inverseDirection;
  vec3 nearPlane = min(a, b), farPlane = max(a, b);
  float entry = max(0.0, max(nearPlane.x, max(nearPlane.y, nearPlane.z)));
  float exit = min(distanceToSurface, min(farPlane.x, min(farPlane.y, farPlane.z)));
  if (entry >= exit) return color;
  vec3 axis = normalize(beamTarget - beamOrigin);
  float beamLength = length(beamTarget - beamOrigin);
  float stepLength = (exit - entry) / 24.0;
  float opticalDepth = 0.0;
  for (int sampleIndex = 0; sampleIndex < 24; ++sampleIndex) {
    vec3 point = origin + direction * (entry + (float(sampleIndex) + .5) * stepLength);
    vec3 relative = point - beamOrigin;
    float height = dot(relative, axis);
    if (height < 0.0 || height > beamLength) continue;
    float radius = mix(.85, 3.2, height / beamLength);
    float radial = length(relative - axis * height);
    float density = pow(max(1.0 - radial / radius, 0.0), 2.0);
    opticalDepth += density * stepLength * .15 * beamPower;
  }
  float transmission = exp(-opticalDepth);
  return color * transmission + vec3(.25, .7, 1.0) * (1.0 - transmission) * 1.8;
}

vec3 shade(vec3 p, vec3 geometricNormal, vec3 view, Field field, float footprint, out float environmentVisibility) {
  Settings s = settings;
  if (field.material == 12u) {
    environmentVisibility = 1.0;
    return vec3(.3, 5, 8);
  }
  if (field.material == 2u) {
    environmentVisibility = 1.0;
    return vec3(22.0, 7.0, .8);
  }
  Material material = materials[field.material];
  vec3 n = geometricNormal;
  vec3 gradient = surfaceBumpGradient(p, material, footprint);
  n = normalize(n - (gradient - n * dot(n, gradient)) * material.properties.y);
  vec3 q = p * material.detail.x + material.properties.w;
  float variation = (fbm(q * .7) - .5) * material.detail.y;
  float grainFade = 1.0 - smoothstep(.002, .016, footprint * material.detail.x);
  float grain = (noise(q * 95.0) - .5) * material.detail.y * grainFade;
  vec3 base = material.colorRoughness.xyz * (field.tone + variation + grain);
  if (field.material == 15u) {
    vec3 hullPoint = buriedSaucerPoint(p);
    float radial = length(hullPoint.xz / vec2(11, 8));
    float panel = fract(atan(hullPoint.z, hullPoint.x) * 12.0 / (2.0 * pi));
    float seam = 1.0 - smoothstep(.01, .035, min(panel, 1.0 - panel));
    float stripe = smoothstep(.65, .68, radial) * (1.0 - smoothstep(.77, .80, radial));
    float corrosion = .65 * noise(hullPoint * .65 + vec3(7, 19, 31))
                    + .35 * noise(hullPoint * 2.1 + vec3(41, 13, 5));
    float rust = smoothstep(.25, .62, corrosion);
    vec3 oxidized = mix(vec3(.12, .055, .018), vec3(.34, .12, .027), corrosion);
    base = mix(vec3(.11, .12, .095), oxidized, .65 + .35 * rust);
    float streaks = noise(hullPoint * vec3(7, .35, 7) + 91.0);
    base *= (.72 + .28 * streaks) * mix(1.0, .3, seam);
    float paint = smoothstep(.68, .83, noise(hullPoint * 1.3 + 61.0));
    base = mix(base, vec3(.075, .115, .095), stripe * paint * .45);
    float dust = (1.0 - smoothstep(.05, 1.1, p.y - terrainHeight(p.xz))) * .8;
    dust = max(dust, max(geometricNormal.y, 0.0) * smoothstep(.50, .78, corrosion) * .5);
    base = mix(base, vec3(.48, .33, .18), dust);
  }
  if (field.material == 5u) {
    vec3 clothPoint = jointPoint(p, -1, 1);
    float band = fract(clothPoint.y * 3.98 + atan(clothPoint.z, clothPoint.x) * .24);
    float seam = 1.0 - smoothstep(.025, .1, min(band, 1.0 - band));
    base *= mix(1.0, .52, seam);
  }
  if (field.material == 13u || field.material == 14u) {
    vec3 signPoint = jointPoint(p, -1, 4);
    if (field.material == 14u) signPoint = signBoardPoint(signPoint);
    float wood = .5 + .5 * sin(signPoint.x * 65.0 + 3.0 * noise(signPoint * vec3(5, .6, 5)));
    base *= .82 + .18 * wood;
    if (field.material == 14u) {
        float antialias = max(.002, footprint * .6);
        float lettering = 1.0 - smoothstep(-antialias, antialias, dangerText(signPoint.xy));
        base = mix(base, vec3(.92, .88, .76), lettering);
    }
  }
  float roughness = clamp(material.colorRoughness.w + (noise(q * 3.0) - .5) * material.detail.z, .04, 1.0);
  if (field.material == 11u) {
    vec3 hullPoint = jointPoint(p, -1, 3);
    float radial = length(hullPoint.xz) / ufoRadius;
    float angle = atan(hullPoint.z, hullPoint.x);
    float radialPhase = fract(radial * 4.0);
    float angularPhase = fract(angle * 12.0 / (2.0 * pi));
    float radialSeam = 1.0 - smoothstep(.005, .018, min(radialPhase, 1.0 - radialPhase));
    float angularSeam = 1.0 - smoothstep(.006, .022, min(angularPhase, 1.0 - angularPhase));
    float seam = max(radialSeam, angularSeam) * smoothstep(.35, .6, radial);
    base *= mix(1.0, .38, seam);
    roughness = mix(.19, .38, seam);
  }
  float metallic = material.properties.x;
  float noL = saturate(dot(n, s.sunDirection.xyz));
  float visibility = noL > 0.0 && s.sunColorIntensity.w > 0.0 ? softShadow(p, geometricNormal) : 0.0;
  float ao = ambientOcclusion(p, geometricNormal);
  vec3 localPoint = jointPoint(p, -1, 0);
  float enclosure = smoothstep(0.0, .8, -pyramid(localPoint, 59.0, 75.0, 1u).distance);
  environmentVisibility = 1.0;
  if (enclosure > 0.0) environmentVisibility = mix(1.0, skyVisibility(p, geometricNormal), enclosure);
  vec3 bouncedLight = vec3(0);
  if (field.material >= 5u && field.material <= 10u) bouncedLight = torchBounceLighting(p, base) * ao;
  if (s.counts.w == 1u) return base;
  if (s.counts.w == 2u) return n * .5 + .5;
  if (s.counts.w == 3u) return vec3(visibility);
  if (s.counts.w == 4u) return vec3(ao);
  vec3 illumination = evaluateLight(base, roughness, metallic, n, view, s.sunDirection.xyz) * s.sunColorIntensity.xyz * s.sunColorIntensity.w * visibility
       + torchLighting(p, geometricNormal, n, view, base, roughness, metallic) + bouncedLight
       + ufoSpotLighting(p, geometricNormal, n, view, base, roughness, metallic)
       + base * (1.0 - metallic) * s.ambientExposure.xyz * ao * environmentVisibility
       + base * metallic * vec3(dot(hazeColor(reflect(-view, n)), vec3(.2126, .7152, .0722))) * .8 * environmentVisibility;
  if (field.material >= 5u && field.material <= 10u) illumination *= mummyReveal;
  if (field.material == 11u) {
    vec3 reflected = reflect(-view, n);
    vec3 localReflection = (joints[3].inverseWorld * vec4(reflected, 0)).xyz;
    vec3 environment = mix(vec3(.025, .035, .05), vec3(.35, .5, .7), smoothstep(-.2, .8, localReflection.y));
    float strip = exp(-pow((localReflection.z + .45) * 10.0, 2.0)) * smoothstep(-.1, .6, localReflection.y);
    environment += vec3(2.8, 2.9, 3.0) * strip;
    environment += hazeColor(reflected) * 1.5;
    float grazing = pow(1.0 - max(dot(n, view), 0.0), 5.0);
    illumination += mix(base, vec3(1), grazing) * environment * ao;
  }
  return illumination;
}

vec2 rayBoxInterval(vec3 origin, vec3 direction, vec3 center, vec3 halfSize) {
  vec3 inverseDirection = mix(vec3(-1), vec3(1), greaterThanEqual(direction, vec3(0)))
                        / max(abs(direction), vec3(1e-8));
  vec3 a = (center - halfSize - origin) * inverseDirection;
  vec3 b = (center + halfSize - origin) * inverseDirection;
  vec3 nearPlane = min(a, b);
  vec3 farPlane = max(a, b);
  return vec2(max(0.0, max(nearPlane.x, max(nearPlane.y, nearPlane.z))),
              min(settings.tracing.x, min(farPlane.x, min(farPlane.y, farPlane.z))));
}

vec2 jointRayInterval(vec3 origin, vec3 direction, int joint, vec3 center, vec3 halfSize) {
  vec3 localOrigin = (joints[joint].inverseWorld * vec4(origin, 1)).xyz;
  vec3 localDirection = (joints[joint].inverseWorld * vec4(direction, 0)).xyz;
  return rayBoxInterval(localOrigin, localDirection, center, halfSize);
}

vec2 mergeRayRange(vec2 range, vec2 candidate) {
  if (candidate.x > candidate.y) return range;
  return vec2(min(range.x, candidate.x), max(range.y, candidate.y));
}

vec2 includeObjectRange(vec2 range, vec2 candidate, uint mask) {
  if (candidate.x > candidate.y) return range;
  primaryObjectMask |= mask;
  return mergeRayRange(range, candidate);
}

vec2 sceneRayRange(vec3 origin, vec3 direction) {
  primaryObjectMask = 0u;
  float maximum = settings.tracing.x;
  vec2 range = vec2(1e9, -1e9);
  if (abs(direction.y) < 1e-8) {
    if (origin.y <= 4.0) range = vec2(0, maximum);
  }
  else if (direction.y < 0.0) {
    float entry = max(0.0, (4.0 - origin.y) / direction.y);
    if (entry <= maximum) range = vec2(entry, maximum);
  }
  else if (origin.y <= 4.0) {
    range = vec2(0, min(maximum, (4.0 - origin.y) / direction.y));
  }
  if (range.x <= range.y) primaryObjectMask |= 1u;
  range = includeObjectRange(range, jointRayInterval(origin, direction, 0, vec3(0, 36, 13), vec3(62, 41, 75)), 2u);
  range = includeObjectRange(range, jointRayInterval(origin, direction, 4, vec3(0, 1.3, .1), vec3(2.7, 1.9, .7)), 4u);
  if (mummyActive) range = includeObjectRange(range, jointRayInterval(origin, direction, 1, vec3(0, 2.5, .5), vec3(2.8, 3.1, 3.0)), 8u);
  if (ufoActive) range = includeObjectRange(range, jointRayInterval(origin, direction, 3, vec3(0, 1.4, 0), vec3(7.6, 4.9, 7.6)), 16u);
  return includeObjectRange(range, rayBoxInterval(origin, direction, vec3(34, 2, -58), vec3(19.5, 11.5, 17.5)), 32u);
}

vec3 renderRay(vec3 origin, vec3 direction, float pixelAngle) {
  Settings s = settings;
  vec2 range = sceneRayRange(origin, direction);
  float maximum = min(s.tracing.x, range.y);
  if (range.x > maximum) return s.counts.w == 5u ? vec3(0) : applyTractorBeam(sky(direction), origin, direction, s.tracing.x);
  float t = range.x;
  for (uint step = 0u; step < s.counts.z; ++step) {
    vec3 p = origin + t * direction;
    Field field = sceneField(p);
    float tolerance = max(s.tracing.y, t * pixelAngle * s.quality.w);
    if (field.distance < tolerance) {
      vec3 n = normalAt(p, max(tolerance * .6, .0003), field);
      if (s.counts.w == 5u) return vec3(float(step) / float(s.counts.z), .15, 1.0 - float(step) / float(s.counts.z));
      float environmentVisibility;
      vec3 color = shade(p, n, -direction, field, t * pixelAngle, environmentVisibility);
      return s.counts.w == 0u ? applyTractorBeam(applyFog(color, origin, direction, t), origin, direction, t) : color;
    }
    t += field.distance * s.quality.z;
    if (t > maximum) return s.counts.w == 5u ? vec3(0) : applyTractorBeam(sky(direction), origin, direction, s.tracing.x);
  }
  return vec3(1, 0, 1);
}

vec3 toneMap(vec3 color) { return displayColor(color, settings.ambientExposure.w); }


const float ufoInboundDistances[65] = float[65](0.000000, 3.576064, 7.182876, 10.819364, 14.484420, 18.176907, 21.895657, 25.639479, 29.407154, 33.197442, 37.009083, 40.840793, 44.691275, 48.559212, 52.443272, 56.342110, 60.254365, 64.178666, 68.113631, 72.057865, 76.009966, 79.968522, 83.932114, 87.899314, 91.868691, 95.838804, 99.808210, 103.775461, 107.739104, 111.697684, 115.649743, 119.593821, 123.528458, 127.452190, 131.363557, 135.261096, 139.143347, 143.008852, 146.856154, 150.683800, 154.490342, 158.274334, 162.034339, 165.768922, 169.476658, 173.156130, 176.805929, 180.424657, 184.010926, 187.563363, 191.080608, 194.561315, 198.004158, 201.407827, 204.771034, 208.092516, 211.371033, 214.605374, 217.794360, 220.936844, 224.031719, 227.077919, 230.074425, 233.020270, 235.914543);
const float ufoOutboundDistances[65] = float[65](0.000000, 1.687149, 3.402184, 5.144823, 6.914764, 8.711694, 10.535283, 12.385193, 14.261071, 16.162558, 18.089285, 20.040873, 22.016941, 24.017097, 26.040948, 28.088093, 30.158130, 32.250650, 34.365246, 36.501504, 38.659012, 40.837354, 43.036114, 45.254877, 47.493226, 49.750745, 52.027020, 54.321635, 56.634178, 58.964239, 61.311407, 63.675277, 66.055445, 68.451509, 70.863071, 73.289738, 75.731119, 78.186827, 80.656481, 83.139703, 85.636120, 88.145366, 90.667079, 93.200902, 95.746486, 98.303486, 100.871567, 103.450398, 106.039656, 108.639025, 111.248197, 113.866874, 116.494763, 119.131582, 121.777058, 124.430925, 127.092930, 129.762827, 132.440383, 135.125372, 137.817582, 140.516811, 143.222869, 145.935578, 148.654772);

vec3 cubicFlightPoint(vec3 a, vec3 b, vec3 c, vec3 d, float t) {
    float u = 1.0 - t;
    return u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d;
}

vec3 flightAtDistance(vec3 a, vec3 b, vec3 c, vec3 d, float distances[65], float distanceAlongPath) {
    int segments = int(min(iResolution.x, 64.0));
    for (int segment = 0; segment < segments; ++segment) {
        if (distanceAlongPath <= distances[segment + 1]) {
            float fraction = clamp((distanceAlongPath - distances[segment])
                                   / (distances[segment + 1] - distances[segment]), 0.0, 1.0);
            float t = (float(segment) + fraction) / 64.0;
            return cubicFlightPoint(a, b, c, d, t);
        }
    }
    return d;
}

vec3 ufoCruisePosition(vec3 origin, float flightTime) {
    vec3 flyby = vec3(13.0, 2.0, 14.0);
    vec3 direction = normalize(vec3(flyby.x - origin.x, 0, flyby.z - origin.z));
    vec3 side = vec3(-direction.z, 0, direction.x);
    float accelerationDuration = 1.2;
    float speed = ufoInboundDistances[64] / (7.4 - .5 * accelerationDuration);
    float ramp = clamp(flightTime / accelerationDuration, 0.0, 1.0);
    float distanceAlongPath = speed * (accelerationDuration * ramp * ramp * ramp * (1.0 - .5 * ramp)
                            + max(flightTime - accelerationDuration, 0.0));
    if (distanceAlongPath <= ufoInboundDistances[64]) {
        vec3 firstControl = origin + direction * 75.0 + side * 12.0;
        vec3 secondControl = flyby - direction * 60.0 + side * 12.0;
        secondControl.y = flyby.y;
        return flightAtDistance(origin, firstControl, secondControl, flyby, ufoInboundDistances, distanceAlongPath);
    }
    vec3 firstControl = flyby + direction * 35.0 - side * 7.0;
    vec3 secondControl = flyby + direction * 90.0 - side * 12.0;
    secondControl.y = 18.0;
    vec3 end = flyby + direction * 140.0;
    end.y = 45.0;
    return flightAtDistance(flyby, firstControl, secondControl, end, ufoOutboundDistances,
                            distanceAlongPath - ufoInboundDistances[64]);
}

float solarSegment(float time, float duration, float startAngle, float endAngle,
                   float startSpeed, float endSpeed) {
    float t = clamp(time / duration, 0.0, 1.0);
    float t2 = t * t;
    float t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * startAngle
         + (t3 - 2.0 * t2 + t) * duration * startSpeed
         + (-2.0 * t3 + 3.0 * t2) * endAngle
         + (t3 - t2) * duration * endSpeed;
}

void setupScene() {
    float loopClock = mod(iTime, loopDuration);
    musicPhase = pi * musicBeatsPerLoop * (loopClock - musicBeatOffset) / loopDuration;
    setJoint(0, -1, vec3(-140, -2.5, -240), vec3(0, radians(10.0), 0), 1.0);
    for (int index = 0; index < 2; ++index) {
        torchPositions[index] = (joints[0].world * vec4(torchLocalPosition(index), 1)).xyz;
        float phase = float(index) * 2.3;
        torchIntensities[index] = 280.0 * (1.0 + .07 * sin(iTime * 8.0 + phase) + .04 * sin(iTime * 13.0 + phase));
    }
    vec3 sunOrbitStart = normalize(vec3(-.08, .28, -.96));
    vec3 sunOrbitFront = normalize(vec3(-.5, .65, .57));
    vec3 sunOrbitTangent = normalize(sunOrbitFront - sunOrbitStart * dot(sunOrbitFront, sunOrbitStart));
    float approachDuration = 8.0;
    float lightingDuration = 10.0;
    float mummyExitEnd = 11.0;
    float ufoArrivalStart = mummyExitEnd + .5;
    float ufoArrivalEnd = ufoArrivalStart + 2.0;
    float abductionStart = ufoArrivalEnd + .6;
    float abductionEnd = abductionStart + 4.5;
    float hatchCloseEnd = abductionEnd + .7;
    float ufoDeparture = hatchCloseEnd + .15;
    float mummyWalkSpeed = 3.0;
    float captureEaseDuration = .4;
    float interceptZ = 58.0 + mummyWalkSpeed * (abductionStart - mummyExitEnd + captureEaseDuration);
    float sunsetArc = radians(190.0);
    float orbitHeight = length(vec2(sunOrbitStart.y, sunOrbitTangent.y));
    float dawnAngle = 2.0 * pi + asin(-.2 / orbitHeight) - atan(sunOrbitStart.y, sunOrbitTangent.y);
    float returnStart = ufoDeparture;
    float returnEnd = returnStart + approachDuration;
    float dawnEnd = returnEnd + 2.0;
    float initialHoldDuration = 3.0;
    float cycleClock = loopClock * (dawnEnd + initialHoldDuration) / loopDuration;
    float cycleTime = max(cycleClock - initialHoldDuration, 0.0);
    float fallTime = max(min(cycleClock, initialHoldDuration) - .7, 0.0);
    float fall = 1.0 - exp(-2.2 * fallTime) * (cos(7.0 * fallTime) + (2.2 / 7.0) * sin(7.0 * fallTime));
    signAngle = -.45 * fall * (1.0 - smoothstep(0.0, approachDuration, cycleTime));
    vec2 signGround = vec2(9.5, -2.0);
    setJoint(4, -1, vec3(signGround.x, terrainHeight(signGround) - .08, signGround.y), vec3(0, -.35, 0), 1.0);
    float approach = smoothstep(0.0, approachDuration, cycleTime)
                   * (1.0 - smoothstep(returnStart, returnEnd, cycleTime));
    float dawnSpeed = (2.0 * pi - dawnAngle) / (dawnEnd - returnStart);
    float sunOrbitAngle;
    if (cycleClock < initialHoldDuration) {
        sunOrbitAngle = solarSegment(cycleClock, initialHoldDuration, 0.0, .25, dawnSpeed, .16);
    }
    else if (cycleTime < lightingDuration) {
        sunOrbitAngle = solarSegment(cycleTime, lightingDuration, .25, sunsetArc, .16, .26);
    }
    else if (cycleTime < returnStart) {
        sunOrbitAngle = solarSegment(cycleTime - lightingDuration, returnStart - lightingDuration,
                                     sunsetArc, dawnAngle, .26, dawnSpeed);
    }
    else {
        sunOrbitAngle = dawnAngle + dawnSpeed * (cycleTime - returnStart);
    }
    float emergenceTime = clamp((cycleTime - 5.8) / (mummyExitEnd - 5.8), 0.0, 1.0);
    float emergence = smoothstep(0.0, 1.0, emergenceTime);
    float abduction = smoothstep(abductionStart, abductionEnd, cycleTime);
    float mummyZ = mix(20.0, 58.0, emergence)
                 + mummyWalkSpeed * (mummyExitEnd - 5.8)
                   * (emergenceTime * emergenceTime * emergenceTime - emergenceTime * emergenceTime);
    mummyZ += mummyWalkSpeed * max(min(cycleTime, abductionStart) - mummyExitEnd, 0.0);
    float captureTime = max(cycleTime - abductionStart, 0.0);
    mummyZ += mummyWalkSpeed * captureEaseDuration * (1.0 - exp(-captureTime / captureEaseDuration));
    mummyGroundZ = mummyZ;
    mummyGroundY = 8.0 - .5 * clamp((mummyZ - 61.4) / 1.2, 0.0, 19.0);
    mummyGroundWeight = 1.0 - smoothstep(0.0, .08, abduction);
    mummyActive = cycleTime >= 5.8 && cycleTime < abductionEnd;
    mummyReveal = smoothstep(35.0, 50.0, mummyZ);
    float mummyFloor = mix(mummyGroundY, 23.77, abduction);
    setJoint(1, 0, vec3(.2 * sin(musicPhase) * abduction, mummyFloor, mummyZ), vec3(0, .6 * abduction, 0), 1.15);
    float headBeat = musicPhase;
    float headAccent = .16 * sin(headBeat) + .055 * sin(headBeat * 3.0);
    setJoint(2, 1, vec3(.1 * sin(headBeat), 2.72 - .08 * cos(headBeat * 2.0), 0),
             vec3(.12 * cos(headBeat), .2 * sin(headBeat * .5), headAccent), 1.0);
    vec3 cameraStart = vec3(4.0, 3.2, 14.0);
    vec3 cameraEnd = (joints[0].world * vec4(0.0, 14.0, 98.0, 1.0)).xyz;
    vec3 targetStart = vec3(0.0, -7.0, -35.0);
    vec3 entranceCenter = (joints[0].world * vec4(0.0, 12.0, 49.5, 1.0)).xyz;
    settings.cameraPosition = vec4(mix(cameraStart, cameraEnd, approach), 0.0);
    settings.cameraTarget = vec4(mix(targetStart, entranceCenter, approach), 0.0);
    ufoActive = cycleTime >= ufoArrivalStart - 1.5 && cycleTime < ufoDeparture + 9.9;
    float arrival = smoothstep(ufoArrivalStart - .9, ufoArrivalEnd, cycleTime);
    vec3 ufoLocal = mix(vec3(-90, 45, 35), vec3(0, 25, interceptZ), arrival);
    vec3 ufoWorld = (joints[0].world * vec4(ufoLocal, 1)).xyz;
    float flightTime = max(cycleTime - returnStart, 0.0);
    vec3 flightDirection = normalize(vec3(13.0 - ufoWorld.x, 0, 14.0 - ufoWorld.z));
    if (flightTime > 0.0) {
        ufoWorld = ufoCruisePosition(ufoWorld, flightTime);
        float dip = smoothstep(0.0, .55, flightTime);
        float lift = smoothstep(.55, 1.65, flightTime);
        float settle = 1.0 - smoothstep(1.65, 3.5, flightTime);
        ufoWorld.y += (-1.1 * dip + 3.5 * lift) * settle;
    }
    float ufoYaw = atan(flightDirection.x, flightDirection.z);
    setJoint(3, -1, ufoWorld, vec3(0, ufoYaw, 0), 1.0);
    float ufoBank = radians(9.0) * smoothstep(0.0, .8, flightTime)
                  * (1.0 - smoothstep(1.8, 4.5, flightTime))
                  - radians(5.0) * smoothstep(3.0, 5.0, flightTime)
                  * (1.0 - smoothstep(6.0, 7.25, flightTime));
    if (abs(ufoBank) > .00001) {
        vec4 right = joints[3].world[0];
        vec4 up = joints[3].world[1];
        joints[3].world[0] = right * cos(ufoBank) + up * sin(ufoBank);
        joints[3].world[1] = up * cos(ufoBank) - right * sin(ufoBank);
        joints[3].inverseWorld = inverse(joints[3].world);
    }
    beamOrigin = (joints[3].world * vec4(0, -1.25, 0, 1)).xyz;
    beamTarget = (joints[0].world * vec4(0, mummyGroundY, mummyZ, 1)).xyz;
    float hatchOpen = smoothstep(ufoArrivalEnd - .4, abductionStart, cycleTime)
                    * (1.0 - smoothstep(abductionEnd, hatchCloseEnd, cycleTime));
    hatchRadius = 3.5 * hatchOpen;
    beamPower = smoothstep(ufoArrivalEnd, abductionStart, cycleTime)
              * (1.0 - smoothstep(abductionEnd - .15, abductionEnd + .05, cycleTime));
    settings.cameraUpFov = vec4(0.0, 1.0, 0.0, 60.0);
    settings.sunDirection = vec4(-0.08, 0.28, -0.96, 0.00465);
    settings.sunColorIntensity = vec4(1.0, 0.91, 0.77, 8.0);
    settings.ambientExposure = vec4(0.42, 0.37, 0.31, -0.15);
    settings.skyZenith = vec4(0.085, 0.14, 0.23, 1.0);
    settings.skyHorizon = vec4(0.5, 0.58, 0.66, 0.0015);
    settings.tracing = vec4(1600.0, 0.002, 1.2, 0.65);
    settings.shadows = vec4(0.025, 210.0, 44.0, 0.0);
    settings.quality = vec4(256.0, 3.0, 0.9, 0.25);
    settings.sunDirection.xyz = sunOrbitStart * cos(sunOrbitAngle) + sunOrbitTangent * sin(sunOrbitAngle);
    float eveningProgress = smoothstep(radians(110.0), radians(190.0), sunOrbitAngle);
    float morningProgress = smoothstep(dawnAngle, 2.0 * pi, sunOrbitAngle);
    float sunlight = 1.0 - smoothstep(radians(110.0), radians(166.0), sunOrbitAngle);
    sunlight += morningProgress;
    float dusk = smoothstep(radians(100.0), radians(155.0), sunOrbitAngle)
               * (1.0 - morningProgress);
    nightAmount = eveningProgress * (1.0 - morningProgress);
    settings.sunColorIntensity = vec4(mix(vec3(1, .91, .77), vec3(1, .28, .07), dusk), 8.0 * sunlight);
    vec3 eveningZenith = mix(vec3(.085, .14, .23), vec3(.09, .045, .11), dusk);
    vec3 eveningHorizon = mix(vec3(.5, .58, .66), vec3(.55, .16, .065), dusk);
    settings.skyZenith.xyz = mix(eveningZenith, vec3(.0004, .0008, .0025), nightAmount);
    settings.skyHorizon.xyz = mix(eveningHorizon, vec3(.002, .003, .007), nightAmount);
    settings.ambientExposure.xyz = mix(vec3(.42, .37, .31), vec3(.003, .005, .012), nightAmount);
    settings.counts = uvec4(0, 2, 4000, 0);
    materials[0] = Material(vec4(0.68, 0.46, 0.26, 1.0), vec4(0.0, 1.7, 1.0, 42.0), vec4(1.0, 0.38, 0.12, 0.0));
    materials[1] = Material(vec4(0.5, 0.345, 0.18, 0.87), vec4(0.0, 1.3, 2.0, 15.0), vec4(1.3, 0.45, 0.15, 0.0));
    materials[2] = Material(vec4(1, .3, .05, 1), vec4(0), vec4(1, 0, 0, 0));
    materials[3] = Material(vec4(.12, .065, .03, .55), vec4(.65, 0, 0, 0), vec4(1, .1, .1, 0));
    materials[4] = Material(vec4(1.0, .63, .12, .24), vec4(1.0, 0, 0, 0), vec4(1, .02, .02, 0));
    materials[5] = Material(vec4(.64, .56, .37, .9), vec4(0, .35, 2, 71), vec4(3, .15, .08, 0));
    materials[6] = Material(vec4(.94, .81, .38, .22), vec4(0, 0, 0, 0), vec4(1, .015, .01, 0));
    materials[7] = Material(vec4(.025, .36, .25, .2), vec4(0, 0, 0, 0), vec4(1, .05, .015, 0));
    materials[8] = Material(vec4(.003, .004, .002, .16), vec4(0, 0, 0, 0), vec4(1, 0, 0, 0));
    materials[9] = Material(vec4(.025, .004, .003, .8), vec4(0), vec4(1, 0, 0, 0));
    materials[10] = Material(vec4(.34, .055, .045, .5), vec4(0), vec4(1, 0, 0, 0));
    materials[11] = Material(vec4(.55, .62, .68, .19), vec4(1.0, 0, 0, 0), vec4(1, .02, .03, 0));
    materials[12] = Material(vec4(.2, .8, 1, .2), vec4(0), vec4(1, 0, 0, 0));
    materials[13] = Material(vec4(.26, .11, .035, .88), vec4(0), vec4(1, .08, .05, 0));
    materials[14] = Material(vec4(.55, .018, .012, .78), vec4(0), vec4(1, .08, .05, 0));
    materials[15] = Material(vec4(.22, .075, .022, .98), vec4(.02, .6, 2.0, 131), vec4(.8, .12, .03, 0));
    materials[16] = Material(vec4(.025, .035, .032, .9), vec4(0), vec4(1, .1, .05, 0));

}

void mainImage(out vec4 color, in vec2 pixel) {
    setupScene();
    Settings s = settings;
    vec3 forward = normalize(s.cameraTarget.xyz - s.cameraPosition.xyz);
    vec3 right = normalize(cross(forward, s.cameraUpFov.xyz));
    vec3 up = cross(right, forward);
    vec2 uv = (pixel - .5 * iResolution.xy) / iResolution.y;
    float tangent = tan(s.cameraUpFov.w * pi / 360.0);
    vec3 ray = normalize(forward + 2.0 * tangent * (uv.x * right + uv.y * up));
    vec3 radiance = renderRay(s.cameraPosition.xyz, ray, 2.0 * tangent / iResolution.y);
    color = vec4(toneMap(radiance), 1);
}



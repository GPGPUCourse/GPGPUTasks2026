const float EPS = 0.00055;
const float FAR = 80.0;
const vec3 SKIN = vec3(0.33, 0.86, 0.09);

// sphere with center in (0, 0, 0)
float sdSphere(vec3 p, float r)
{
    return length(p) - r;
}

// XZ plane
float sdPlane(vec3 p)
{
    return p.y;
}

// косинус который пропускает некоторые периоды, удобно чтобы махать ручкой не все время
float lazycos(float angle)
{
    int nsleep = 10;

    int iperiod = int(angle / 6.28318530718) % nsleep;
    if (iperiod < 3) {
        return cos(angle);
    }

    return 1.0;
}

float sdCapsule(vec3 p, vec3 a, vec3 b, float r) {
    vec3 ab = b - a;
    float t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    return length(p - a - t * ab) - r;
}

float smoothUnion(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - 0.25 * k * h * h;
}

vec4 sdBody(vec3 p) {
    float body = sdSphere((p - vec3(0.0, 0.46, 0.0)) / vec3(1.0, 1.04, 0.90), 0.355) * 0.90;

    vec3 q = vec3(abs(p.x), p.yz);
    float leg = sdCapsule(q, vec3(0.14, 0.19, 0.0), vec3(0.16, 0.071, 0.006), 0.047);
    float foot = sdCapsule(q, vec3(0.16, 0.051, 0.005), vec3(0.172, 0.047, 0.082), 0.047);
    body = smoothUnion(body, smoothUnion(leg, foot, 0.024), 0.038);

    float wave = p.x > 0.0 ? 0.5 * (1.0 - lazycos(5.4 * iTime)) : 0.0;
    float angle = mix(-0.86, 1.13, wave);
    vec3 shoulder = vec3(0.287, 0.443, 0.002);
    vec3 elbow = vec3(0.385, 0.381, 0.022);
    vec3 hand = elbow + vec3(0.122 * cos(angle), 0.122 * sin(angle), 0.030);
    float upper = sdCapsule(q, shoulder, elbow, 0.039);
    float lower = sdCapsule(q, elbow, hand, 0.032);
    float arm = smoothUnion(upper, lower, 0.025);
    arm = smoothUnion(arm, sdSphere(q - hand, 0.043), 0.015);
    return vec4(smoothUnion(body, arm, 0.047), SKIN);
}

vec4 sdEye(vec3 p) {
    vec3 q = p - vec3(0.0, 0.492, 0.230);
    float d = sdSphere(q, 0.217);

    float front = dot(q, normalize(vec3(0.0, 0.035, 1.0))) / 0.217;
    vec3 color = mix(vec3(0.90, 0.93, 0.90), vec3(0.15, 0.25, 0.32), smoothstep(0.645, 0.661, front));
    vec3 iris = mix(vec3(0.09, 0.50, 0.84), vec3(0.21, 0.78, 0.98), smoothstep(0.68, 0.89, front));
    color = mix(color, iris, smoothstep(0.694, 0.709, front));
    color = mix(color, vec3(0.014, 0.022, 0.027), smoothstep(0.879, 0.892, front));
    return vec4(d, color);
}

vec4 sdMonster(vec3 p)
{
    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    p -= vec3(0.0, 0.0, -0.7);

    vec4 res = sdBody(p);

    vec4 eye = sdEye(p);
    if (eye.x < res.x) {
        res = eye;
    }

    return res;
}


vec4 sdTotal(vec3 p)
{
    vec4 res = sdMonster(p);


    float dist = sdPlane(p);
    if (dist < res.x) {
        res = vec4(dist, vec3(1.0, 0.0, 0.0));
    }

    return res;
}

// see https://iquilezles.org/articles/normalsSDF/
vec3 calcNormal( in vec3 p ) // for function f(p)
{
    const float eps = 0.0001; // or some other value
    const vec2 h = vec2(eps,0);
    return normalize( vec3(sdTotal(p+h.xyy).x - sdTotal(p-h.xyy).x,
    sdTotal(p+h.yxy).x - sdTotal(p-h.yxy).x,
    sdTotal(p+h.yyx).x - sdTotal(p-h.yyx).x ) );
}


vec4 raycast(vec3 ray_origin, vec3 ray_direction)
{
    float floorT = ray_direction.y < 0.0 ? -ray_origin.y / ray_direction.y : FAR;
    float limit = min(floorT, FAR);
    float t = 0.0;
    for (int i = 0; i < 100; ++i) {
        if (t >= limit) {
            break;
        }

        vec4 hit = sdMonster(ray_origin + t * ray_direction);
        if (hit.x < EPS) {
            return vec4(t, hit.yzw);
        }
        t += hit.x;
    }
    if (floorT < FAR) {
        return vec4(floorT, 1.0, 0.0, 0.0);
    }
    return vec4(FAR, 0.0, 0.0, 0.0);
}

float shading(vec3 p, vec3 light_source, vec3 normal)
{

    vec3 light_dir = normalize(light_source - p);

    float shading = dot(light_dir, normal);

    return max(shading, 0.0);
}

// phong model, see https://en.wikibooks.org/wiki/GLSL_Programming/GLUT/Specular_Highlights
float specular(vec3 p, vec3 light_source, vec3 N, vec3 camera_center, float shinyness)
{
    vec3 L = normalize(p - light_source);
    vec3 R = reflect(L, N);

    vec3 V = normalize(camera_center - p);

    return pow(max(dot(R, V), 0.0), shinyness);
}

float castShadow(vec3 p, vec3 normal, vec3 light_source)
{
    vec3 origin = p + 4.0 * EPS * normal;

    vec3 light_dir = normalize(light_source - origin);

    float end = length(light_source - origin), t = 0.004, visibility = 1.0;
    for (int i = 0; i < 64; ++i) {
        if (t >= end) {
            break;
        }

        float d = sdMonster(origin + t * light_dir).x;
        if (d < EPS) {
            return 0.0;
        }

        visibility = min(visibility, 18.0 * d / t);
        t += d;
    }
    return clamp(visibility, 0.0, 1.0);
}


void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = (fragCoord) / iResolution.y;

    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);


    vec3 ray_origin = vec3(0.0, 0.5, 1.0);
    vec3 ray_direction = normalize(vec3(uv - 0.5*wh, -1.0));


    vec4 res = raycast(ray_origin, ray_direction);
    if (res.x >= FAR) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 col = res.yzw;


    vec3 surface_point = ray_origin + res.x*ray_direction;
    vec3 normal = calcNormal(surface_point);

    // fancy checker floor pattern
    bool floorHit = surface_point.y < 0.0002;
    if (floorHit) {
        vec2 tile = floor(surface_point.xz / 0.27);
        float checker = mod(tile.x + tile.y, 2.0) - 0.5;
        float footprint = res.x / (iResolution.y * max(-ray_direction.y, 0.0));
        col *= 1.0 + 0.18 * checker * (1.0 - smoothstep(0.05, 0.23, footprint));
    }

    vec3 light_source = vec3(-1.7 + 0.9 * sin(iTime), 3.2, 1.8);

    float diffuse = shading(surface_point, light_source, normal);
    float highlight = specular(surface_point, light_source, normal, ray_origin, 30.0);
    float visibility = castShadow(surface_point, normal, light_source);

    // gloss
    float gloss = col.g > 1.8 * col.b ? 0.0 : 1.0;
    col = col * (0.3 + 0.7 * diffuse * visibility) + vec3(gloss * highlight * visibility);


    // Output to screen
    fragColor = vec4(col, 1.0);
}
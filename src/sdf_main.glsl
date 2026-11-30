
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

float smoothUnion(float a, float b, float k)
{
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
vec4 sdBody(vec3 p)
{
    vec3 q = p - vec3(0.0, 0.45, -0.7);
    q.y *= 0.8;

    float d = sdSphere(q, 0.35);
    vec3 left_arm = p - vec3(-0.36, 0.42, -0.7);
    left_arm.y *= 0.5;
    
    d = smoothUnion(d, sdSphere(left_arm, 0.065), 0.04);
    
    
    
    float angle = 0.9 * (1.0 - lazycos(iTime * 3.0));
    float c = cos(angle);
    float s = sin(angle);

    vec3 right_arm = p - vec3(0.32, 0.52, -0.7);

    right_arm.xy = vec2(
        c * right_arm.x + s * right_arm.y,
       -s * right_arm.x + c * right_arm.y);

    right_arm -= vec3(0.04, -0.10, 0.0);
    right_arm.y *= 0.5;

    d = smoothUnion(d, sdSphere(right_arm, 0.065), 0.04);

    d = smoothUnion(
        d, sdSphere(p - vec3(-0.11, 0.0, -0.7), 0.08), 0.04);

    d = smoothUnion(
        d, sdSphere(p - vec3(0.11, 0.0, -0.7), 0.08), 0.04);
     
    
        
    return vec4(d, vec3(0.1, 0.8, 0.03));
}

vec4 sdEye(vec3 p)
{
    vec3 gaze_offset = vec3(
        0.025 * sin(iTime),
        0.015 * sin(iTime * 0.7),
        0.0);

    float phase = mod(iTime, 4.0);
    float blink = 1.0 - smoothstep(
        0.0, 0.12, abs(phase - 3.5));

    float lid_height = mix(0.81, 0.47, blink);

    float white = sdSphere(
        p - vec3(0.0, 0.64, -0.43), 0.16);

    vec4 res = vec4(white, vec3(1.0));

    float iris = sdSphere(
        p - vec3(0.0, 0.64, -0.29) - gaze_offset, 0.09);

    if (iris < res.x)
        res = vec4(iris, vec3(0.0, 0.65, 0.8));

    float pupil = sdSphere(
        p - vec3(0.0, 0.64, -0.22) - gaze_offset, 0.045);

    if (pupil < res.x)
        res = vec4(pupil, vec3(0.0));

    float lid = p.y - lid_height;

    if (lid > res.x)
        res = vec4(lid, vec3(0.1, 0.8, 0.03));

    return res;
}
vec4 sdMonster(vec3 p)
{
    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    p -= vec3(0.0, 0.08, 0.0);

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

    float EPS = 1e-3;


    // p = ray_origin + t * ray_direction;

    float t = 0.0;

    for (int iter = 0; iter < 200; ++iter) {
        vec4 res = sdTotal(ray_origin + t*ray_direction);
        t += res.x;
        if (res.x < EPS) {
            return vec4(t, res.yzw);
        }
    }

    return vec4(1e10, vec3(0.0, 0.0, 0.0));
}


float shading(vec3 p, vec3 light_source, vec3 normal)
{

    vec3 light_dir = normalize(light_source - p);

    float shading = dot(light_dir, normal);

    return clamp(shading, 0.5, 1.0);

}

// phong model, see https://en.wikibooks.org/wiki/GLSL_Programming/GLUT/Specular_Highlights
float specular(vec3 p, vec3 light_source, vec3 N, vec3 camera_center, float shinyness)
{
    vec3 L = normalize(p - light_source);
    vec3 R = reflect(L, N);

    vec3 V = normalize(camera_center - p);

    return pow(max(dot(R, V), 0.0), shinyness);
}


float castShadow(vec3 p, vec3 light_source)
{

    vec3 light_dir = p - light_source;

    float target_dist = length(light_dir);


    if (raycast(light_source, normalize(light_dir)).x + 0.001 < target_dist) {
        return 0.5;
    }

    return 1.0;
}


void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = fragCoord/iResolution.y;

    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);


    vec3 ray_origin = vec3(0.0, 0.5, 1.0);
    vec3 ray_direction = normalize(vec3(uv - 0.5*wh, -1.0));


    vec4 res = raycast(ray_origin, ray_direction);



    vec3 col = res.yzw;


    vec3 surface_point = ray_origin + res.x*ray_direction;
    vec3 normal = calcNormal(surface_point);

    vec3 light_source = vec3(1.0 + 2.5*sin(iTime), 10.0, 10.0);

    float shad = shading(surface_point, light_source, normal);
    shad = min(shad, castShadow(surface_point, light_source));
    col *= shad;

    float spec = specular(surface_point, light_source, normal, ray_origin, 30.0);
    col += vec3(1.0, 1.0, 1.0) * spec;



    // Output to screen
    fragColor = vec4(col, 1.0);
}
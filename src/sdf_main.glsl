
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

float smin( float a, float b, float k )
{
    k *= 1.0;
    float r = exp2(-a/k) + exp2(-b/k);
    return -k*log2(r);
}

float sdEllipsoid( vec3 p, vec3 r )
{
  float k0 = length(p/r);
  float k1 = length(p/(r*r));
  return k0*(k0-1.0)/k1;
}

float sdCone( vec3 p, vec2 q )
{

  vec2 w = vec2( length(p.xz), p.y );
  vec2 a = w - q*clamp( dot(w,q)/dot(q,q), 0.0, 1.0 );
  vec2 b = w - q*vec2( clamp( w.x/q.x, 0.0, 1.0 ), 1.0 );
  float k = sign( q.y );
  float d = min(dot( a, a ),dot(b, b));
  float s = max( k*(w.x*q.y-w.y*q.x),k*(w.y-q.y)  );
  return sqrt(d)*sign(s);
}



// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
vec4 sdBody(vec3 p)
{
    float d1 = 1e10;
    float d2 = 1e10;

    // TODO
    d1 = sdSphere((p - vec3(0.0, 0.35, -0.7)), 0.38);
    d2 = sdEllipsoid((p - vec3(0.0, 0.8, -0.7)), vec3(0.2, 0.15, 0.3));

    vec3 q_r = p - vec3(0.35, 0.4, -0.7);
    float angle = 0.5;
    float c = cos(angle);
    float s = sin(angle);
    q_r.xy = vec2(c*q_r.x + s*q_r.y, -s*q_r.x + c*q_r.y);
    vec3 q_l = p - vec3(-0.35, 0.4, -0.7);
    angle = -0.5;
    c = cos(angle);
    s = sin(angle);
    q_l.xy = vec2(c*q_l.x + s*q_l.y, -s*q_l.x + c*q_l.y);

    float arm_r = sdEllipsoid(q_r, vec3(0.09, 0.2, 0.09));
    float arm_l = sdEllipsoid(q_l, vec3(0.09, 0.2, 0.09));
    float d = smin(d1, d2, 0.1);
    float d_arms = min(min(d, arm_r), arm_l);

    float leg_r = sdEllipsoid((p - vec3(0.1, 0.0, -0.7)), vec3(0.06, 0.2, 0.09));
    float leg_l = sdEllipsoid((p - vec3(-0.1, 0.0, -0.7)), vec3(0.06, 0.2, 0.09));

    vec2 q_in_cone = vec2(0.05, -0.25);
    float ear_l = sdCone(p - vec3(-0.1, 1.05, -0.6), q_in_cone);
    float ear_r = sdCone(p - vec3(0.1, 1.05, -0.6), q_in_cone);

    float d_legs = min(min(d_arms, leg_r), leg_l);
    float d_all = min(min(d_legs, ear_l), ear_r);
    // return distance and color
    return vec4(d_all, vec3(0.0, 1.0, 0.0));
}

vec4 sdEye(vec3 p)
{
    float d1 = 1e10;
    float d2 = 1e10;

    d1 = sdEllipsoid((p - vec3(0.0, 0.68, -0.34)), vec3(0.17, 0.17, 0.04));
    vec4 white = vec4(d1, vec3(1.0));
    d2 = sdEllipsoid((p - vec3(0.0, 0.68, -0.33)), vec3(0.12, 0.12, 0.06));
    vec4 blue = vec4(d2, vec3(0.0, 0.66, 1));
    float d3 = sdEllipsoid((p - vec3(0.0, 0.68, -0.30)), vec3(0.07, 0.07, 0.04));
    vec4 black = vec4(d3, vec3(0.0));
    return blue.x < white.x ? black.x < blue.x ? black : blue : white;
}

float sdVesicaSegment( in vec3 p, in vec3 a, in vec3 b, in float w )
{
  vec3  c = (a+b)*0.5;
  float l = length(b-a);
  vec3  v = (b-a)/l;
  float y = dot(p-c,v);
  vec2  q = vec2(length(p-c-y*v),abs(y));

  float r = 0.5*l;
  float d = 0.5*(r*r-w*w)/w;
  vec3  h = (r*q.x<d*(q.y-r)) ? vec3(0.0,r,0.0) : vec3(-d,0.0,d+w);

  return length(q-h.xy) - h.z;
}



vec4 sdMouth(vec3 p)
{
    vec3 q = p - vec3(0.0, 0.35, -0.3);

    float mouthD = sdVesicaSegment(
        q, vec3(-0.18, 0.0, 0.0), vec3(0.18, 0.0, 0.0), 0.06
    );
    vec4 res = vec4(mouthD, vec3(0.08, 0.005, 0.02));

    for (int i = 0; i < 2; ++i) {
        float x = (float(i) - 0.5) * 0.075;
        vec2 q_in_cone = 0.03 *vec2(0.5/0.7, 1.0);

        float d = sdCone(q - vec3(x, 0.026, 0.07),
            q_in_cone);

        if (d < res.x) res = vec4(d, vec3(0.8, 0.3, 0.8));
    }
    for (int i = 0; i < 2; ++i) {
        float x = (float(i) - 0.5) * 0.075;
        vec2 q_in_cone = 0.03 *vec2(0.5/0.7, -1.0);

        float d = sdCone(q - vec3(x, -0.018, 0.1),
            q_in_cone);

        if (d < res.x) res = vec4(d, vec3(1.0));
    }

    float tongue = sdEllipsoid(
        q - vec3(0.0, -0.03, 0.07),
        vec3(0.085, 0.025, 0.015)
    );
    if (tongue < res.x)
        res = vec4(tongue, vec3(0.9, 0.18, 0.35));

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

        float phase = mod(iTime, 2.0);
        float closing = smoothstep(3.50, 3.65, phase);
        float opening = smoothstep(3.75, 3.90, phase);
        float blink = closing * (1.0 - opening);

        float lidY = mix(0.87, 0.49, blink);

        float cover = smoothstep(lidY - 0.01, lidY + 0.03, p.y);
        res.yzw = mix(res.yzw, vec3(0.0, 1.0, 0.0), cover);
    }
    vec4 mouth = sdMouth(p);
    if (mouth.x < res.x){
        res = mouth;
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
        if (t > 20.0) break;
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
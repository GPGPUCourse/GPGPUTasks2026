
// sphere with center in (0, 0, 0)
float sdSphere(vec3 p, float r)
{
    return length(p) - r;
}

float sdEllipsoid( vec3 p, vec3 r )
{
  float k0 = length(p/r);
  float k1 = length(p/(r*r));
  return k0*(k0-1.0)/k1;
}

// round sdRoundCone
// r1 - radius for y=0 cone part
// r2 - radius for y=h cone part
// h - height of cone
float sdRoundCone( vec3 p, float r1, float r2, float h )
{
  float b = (r1-r2)/h;
  float a = sqrt(1.0-b*b);

  vec2 q = vec2( length(p.xz), p.y );
  float k = dot(q,vec2(-b,a));
  if( k<0.0 ) return length(q) - r1;
  if( k>a*h ) return length(q-vec2(0.0,h)) - r2;
  return dot(q, vec2(a,b) ) - r1;
}

float sdCone( vec3 p, vec2 c, float h )
{
  // c is the sin/cos of the angle, h is height
  // Alternatively pass q instead of (c,h),
  // which is the point at the base in 2D
  vec2 q = h*vec2(c.x/c.y,-1.0);

  vec2 w = vec2( length(p.xz), p.y );
  vec2 a = w - q*clamp( dot(w,q)/dot(q,q), 0.0, 1.0 );
  vec2 b = w - q*vec2( clamp( w.x/q.x, 0.0, 1.0 ), 1.0 );
  float k = sign( q.y );
  float d = min(dot( a, a ),dot(b, b));
  float s = max( k*(w.x*q.y-w.y*q.x),k*(w.y-q.y)  );
  return sqrt(d)*sign(s);
}

// XZ plane
float sdPlane(vec3 p)
{
    return p.y;
}

// smooth minimum
// exponential
float smin( float a, float b, float k )
{
    k *= 1.0;
    float r = exp2(-a/k) + exp2(-b/k);
    return -k*log2(r);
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

float lazysin(float angle)
{
    int nsleep = 2;

    int iperiod = int(angle / 6.28318530718) % nsleep;
    if (iperiod < 1) {
        return sin(angle);
    }

    return 0.0;
}

// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
vec4 sdBody(vec3 p)
{
    // body
    vec3 bodyP = p - vec3(0.0, 0.48, -0.7);
    float body = sdEllipsoid(bodyP, vec3(0.263, 0.397, 0.31));

    // arms
    float armLength = 0.15;
    float armAngle = radians(30.0);
    float ca = cos(armAngle);
    float sa = sin(armAngle);
    vec3 leftArmP = p - vec3(-0.23, 0.41, -0.7);
    float leftArm = sdRoundCone(vec3(-ca * leftArmP.x + sa * leftArmP.y,
                                     -sa * leftArmP.x - ca * leftArmP.y,
                                     leftArmP.z), 0.052, 0.035, armLength);
    armAngle += radians(50.0) * (1.0 - lazycos(iTime * 10.0));
    ca = cos(armAngle);
    sa = sin(armAngle);
    vec3 rightArmP = p - vec3(0.23, 0.41, -0.7);
    float rightArm = sdRoundCone(vec3(ca * rightArmP.x + sa * rightArmP.y,
                                      sa * rightArmP.x - ca * rightArmP.y,
                                      rightArmP.z), 0.052, 0.035, armLength);
    float arms = min(leftArm, rightArm);

    // legs
    float leftLeg = sdRoundCone(vec3(p.x + 0.12, p.y - 0.08, p.z + 0.7), 0.05, 0.05, 0.2);
    float rightLeg = sdRoundCone(vec3(p.x - 0.12, p.y - 0.08, p.z + 0.7), 0.05, 0.05, 0.2);
    float legs = min(leftLeg, rightLeg);

    // d
    float d = smin(body, arms, 0.01);
    d = smin(d, legs, 0.01);

    // return distance and color
    return vec4(d, vec3(0.0, 1.0, 0.0));
}

vec4 sdEye(vec3 p, vec3 cameraPos)
{
    const vec3 EYE_CENTER = vec3(0.0, 0.63, -0.44);

    float eyeScale = 0.85;
    vec3 fromEye = normalize(cameraPos - EYE_CENTER);
    vec3 eyeOffset = p - EYE_CENTER;

    vec3 eyeRight = normalize(cross(vec3(0.0, 1.0, 0.0), fromEye));
    vec3 eyeUp = cross(fromEye, eyeRight);

    vec3 eyeP = vec3(
        dot(eyeOffset, eyeRight),
        dot(eyeOffset, eyeUp),
        dot(eyeOffset, fromEye)) / eyeScale;

    vec4 res = vec4(sdSphere(eyeP, 0.17), vec3(0.95));

    vec4 iris = vec4(sdSphere(eyeP - vec3(0.0, 0.0, 0.10), 0.115), vec3(0.0, 0.75, 0.9));
    if (iris.x < res.x) res = iris;

    vec4 pupil = vec4(sdSphere(eyeP - vec3(0.0, 0.0, 0.17), 0.065), vec3(0.015, 0.02, 0.025));
    if (pupil.x < res.x) res = pupil;

    vec4 glint = vec4(sdSphere(eyeP - vec3(-0.025, 0.03, 0.22), 0.022), vec3(1.0));
    if (glint.x < res.x) res = glint;
    res.x *= eyeScale;
    return res;
}

vec4 sdHat(vec3 p)
{
    vec3 hatP = p - vec3(0.015, 0.87, -0.67);
    
    float ca = cos(radians(8.0));
    float sa = sin(radians(8.0));
    hatP.xy = vec2(ca * hatP.x - sa * hatP.y,
                   sa * hatP.x + ca * hatP.y);
    hatP.yz = vec2(ca * hatP.y + sa * hatP.z,
                   -sa * hatP.y + ca * hatP.z);

    vec4 res = vec4(sdCone(hatP - vec3(0.0, 0.24, 0.0), normalize(vec2(0.12, 0.24)), 0.24),
                    vec3(0.85, 0.025, 0.04));

    float edge = sdEllipsoid(hatP, vec3(0.15, 0.036, 0.15));
    if (edge < res.x) res = vec4(edge, vec3(1.0));

    float top = sdSphere(hatP - vec3(0.0, 0.24, 0.0), 0.036);
    if (top < res.x) res = vec4(top, vec3(1.0));

    return res;
}

vec4 sdMonster(vec3 p, vec3 cameraPos)
{
    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    // (removed)

    vec4 res = sdBody(p);

    vec4 eye = sdEye(p, cameraPos);
    if (eye.x < res.x) res = eye;

    vec4 hat = sdHat(p);
    if (hat.x < res.x) res = hat;

    return res;
}


vec4 sdChristmasTree(vec3 p)
{
    const vec3 BROWN = vec3(0.32, 0.13, 0.04);
    const vec3 GOLD = vec3(1.0, 0.75, 0.10);
    const vec3 RED = vec3(1.0, 0.08, 0.06);
    const vec3 YELLOW = vec3(1.0, 0.70, 0.06);
    const vec3 BLUE = vec3(0.08, 0.45, 1.0);
    const vec3 GREEN = vec3(0.025, 0.30, 0.09);
    const vec3 LIGHT_GREEN = vec3(0.0, 0.07, 0.0);

    vec3 treeP = p - vec3(-0.63, 0.0, -1.0);

    float angle = 0.6 * iTime;
    float ca = cos(angle);
    float sa = sin(angle);
    treeP.xz = mat2(ca, -sa, sa, ca) * treeP.xz;

    float trunk = sdRoundCone(treeP - vec3(0.0, 0.035, 0.0), 0.035, 0.035, 0.20);
    vec4 res = vec4(trunk, BROWN);

    for (int level = 0; level < 3; ++level) {
        float levelF = float(level);
        float bottom = 0.18 + 0.20 * levelF;
        float radius = 0.30 - 0.0675 * levelF;
        float height = 0.40 - 0.03 * levelF;

        vec3 coneP = treeP - vec3(0.0, bottom + height, 0.0);
        float cone = sdCone(coneP, normalize(vec2(radius, height)), height);

        if (cone < res.x) {
            res = vec4(cone, GREEN + LIGHT_GREEN * levelF);
        }

        float ringRadius = radius * (1.0 - 0.055 / height) + 0.012;
        for (int i = 0; i < 5; ++i) {
            float angle = float(i) * radians(360.0 / 5.0) + levelF * 0.55;
            vec3 center = vec3(ringRadius * sin(angle), bottom + 0.055, ringRadius * cos(angle));
            float ball = sdSphere(treeP - center, 0.026);

            vec3 color = RED;
            if (i % 3 == 1) color = YELLOW;
            if (i % 3 == 2) color = BLUE;

            if (ball < res.x) {
                res = vec4(ball, color);
            }
        }
    }

    float star = sdSphere(treeP - vec3(0.0, 0.94, 0.0), 0.045);
    if (star < res.x) {
        res = vec4(star, GOLD);
    }

    return res;
}

vec4 sdTotal(vec3 p, vec3 cameraPos)
{
    vec4 res = sdMonster(p, cameraPos);

    vec4 tree = sdChristmasTree(p);
    if (tree.x < res.x) res = tree;

    float dist = sdPlane(p);
    if (dist < res.x) {
        res = vec4(dist, vec3(1.0, 0.0, 0.0));
    }

    return res;
}

// see https://iquilezles.org/articles/normalsSDF/
vec3 calcNormal(in vec3 p, vec3 cameraPos) // for function f(p)
{
    const float eps = 0.0001; // or some other value
    const vec2 h = vec2(eps,0);
    return normalize(vec3(
        sdTotal(p+h.xyy, cameraPos).x - sdTotal(p-h.xyy, cameraPos).x,
        sdTotal(p+h.yxy, cameraPos).x - sdTotal(p-h.yxy, cameraPos).x,
        sdTotal(p+h.yyx, cameraPos).x - sdTotal(p-h.yyx, cameraPos).x)
    );
}


vec4 raycast(vec3 ray_origin, vec3 ray_direction, vec3 cameraPos)
{

    float EPS = 1e-3;


    // p = ray_origin + t * ray_direction;

    float t = 0.0;

    for (int iter = 0; iter < 200; ++iter) {
        if (t > 100.0) break;
        vec4 res = sdTotal(ray_origin + t*ray_direction, cameraPos);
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


float castShadow(vec3 p, vec3 light_source, vec3 cameraPos)
{

    vec3 light_dir = p - light_source;

    float target_dist = length(light_dir);


    if (raycast(light_source, normalize(light_dir), cameraPos).x + 0.001 < target_dist) {
        return 0.5;
    }

    return 1.0;
}


void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = fragCoord/iResolution.y;

    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);


    vec3 target = vec3(0.0, 0.48, -0.7);
    float orbitAngle = radians(25.0) * lazysin(iTime * 0.7);

    vec3 ray_origin = target + vec3(1.7 * sin(orbitAngle), 0.02, 1.7 * cos(orbitAngle));

    // same calculations i used in course of comp graphics (wgsl)
    vec3 forward = normalize(target - ray_origin);
    vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 cameraUp = cross(right, forward);

    vec3 ray_direction = normalize(
        forward
        + (uv.x - 0.5 * wh.x) * right
        + (uv.y - 0.5 * wh.y) * cameraUp
    );


    vec4 res = raycast(ray_origin, ray_direction, ray_origin);
    if (res.x > 100.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }



    vec3 col = res.yzw;


    vec3 surface_point = ray_origin + res.x*ray_direction;
    vec3 normal = calcNormal(surface_point, ray_origin);

    vec3 light_source = vec3(1.0 + 2.5*sin(iTime), 10.0, 10.0);

    float shad = shading(surface_point, light_source, normal);
    shad = min(shad, castShadow(surface_point, light_source, ray_origin));
    col *= shad;

    float spec = specular(surface_point, light_source, normal, ray_origin, 30.0);
    col += vec3(1.0, 1.0, 1.0) * spec;



    // Output to screen
    fragColor = vec4(col, 1.0);
}

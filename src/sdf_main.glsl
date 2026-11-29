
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

// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
float sdCapsule(vec3 p, vec3 a, vec3 b, float radius)
{
    vec3 axis = b - a;
    float t = clamp(dot(p - a, axis) / dot(axis, axis), 0.0, 1.0);
    return sdSphere(p - a - t * axis, radius);
}

float smoothUnion(float a, float b, float radius)
{
    float h = max(radius - abs(a - b), 0.0);
    return min(a, b) - h * h / (4.0 * radius);
}

vec4 sdBody(vec3 p)
{
    const float bottomY = 0.02;
    const float halfHeight = 0.47;
    const float centerY = bottomY + halfHeight;
    const float lowerWidth = 0.415;
    const float upperWidth = 0.282;
    const float distanceScale = 0.27;
    const vec3 skinColor = vec3(0.08, 0.97, 0.11);

    float heightFraction = clamp((p.y - bottomY) / (2.0 * halfHeight), 0.0, 1.0);
    float width = mix(lowerWidth, upperWidth, heightFraction);
    vec3 egg = vec3(p.x / width, (p.y - centerY) / halfHeight, p.z / width);
    float bodyDistance = (length(egg) - 1.0) * distanceScale;
    vec3 mirroredPoint = vec3(abs(p.x), p.yz);

    const vec3 hip = vec3(0.095, 0.18, 0.015);
    const vec3 toe = vec3(0.10, -0.023, 0.035);
    const float footRadius = 0.057;
    const float hipBlendRadius = 0.045;
    float footDistance = sdCapsule(mirroredPoint, hip, toe, footRadius);
    bodyDistance = smoothUnion(bodyDistance, footDistance, hipBlendRadius);

    const float restingAngle = 0.50;
    const float waveAmplitude = 0.90;
    const float waveAngularSpeed = 5.0;
    float armAngle = restingAngle;
    if (p.x < 0.0) {
        armAngle += waveAmplitude * (1.0 - lazycos(waveAngularSpeed * iTime));
    }
    const vec3 shoulder = vec3(0.283, 0.465, 0.0);
    const float swingRadius = 0.216;
    const float handForwardOffset = 0.035;
    const float armRadius = 0.046;
    const float shoulderBlendRadius = 0.055;
    vec3 hand = shoulder + vec3(swingRadius * sin(armAngle), -swingRadius * cos(armAngle), handForwardOffset);
    float armDistance = sdCapsule(mirroredPoint, shoulder, hand, armRadius);
    bodyDistance = smoothUnion(bodyDistance, armDistance, shoulderBlendRadius);

    return vec4(bodyDistance, skinColor);
}

vec4 sdEye(vec3 p)
{
    const vec3 eyeCenter = vec3(0.0, 0.660, 0.226);
    const float eyeRadius = 0.184;
    const float minDirectionLength = 0.0001;
    vec3 fromCenter = p - eyeCenter;
    float distanceFromCenter = length(fromCenter);
    vec3 direction = fromCenter / max(distanceFromCenter, minDirectionLength);

    const vec2 irisRimEdge = vec2(0.822, 0.832);
    const vec2 irisEdge = vec2(0.835, 0.875);
    const vec2 pupilEdge = vec2(0.949, 0.955);
    const vec2 glintEdge = vec2(0.996, 0.999);
    float gazeCosine = dot(direction, normalize(vec3(0.0, -0.06, 1.0)));
    float glintCosine = dot(direction, normalize(vec3(0.10, 0.11, 1.0)));

    const vec3 scleraColor = vec3(0.98, 0.98, 1.0);
    const vec3 irisRimColor = vec3(0.015, 0.41, 0.43);
    const vec3 irisColor = vec3(0.02, 1.0, 0.98);
    const vec3 pupilColor = vec3(0.006, 0.012, 0.022);
    vec3 color = mix(scleraColor, irisRimColor, smoothstep(irisRimEdge.x, irisRimEdge.y, gazeCosine));
    color = mix(color, irisColor, smoothstep(irisEdge.x, irisEdge.y, gazeCosine));
    color = mix(color, pupilColor, smoothstep(pupilEdge.x, pupilEdge.y, gazeCosine));
    color = mix(color, vec3(1.0), smoothstep(glintEdge.x, glintEdge.y, glintCosine));
    return vec4(distanceFromCenter - eyeRadius, color);
}

vec4 sdMonster(vec3 p)
{
    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    p -= vec3(0.0, 0.08, -0.7);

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


vec4 raycast(vec3 ray_origin, vec3 ray_direction, float maxDistance)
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
        if (t >= maxDistance) break;
    }

    return vec4(maxDistance, vec3(0.0));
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


float castShadow(vec3 p, vec3 light_source, vec3 normal)
{
    const float shadowBias = 0.004;
    vec3 start = p + shadowBias * normal;
    vec3 light_dir = light_source - start;
    float distanceToLight = length(light_dir);
    if (raycast(start, light_dir / distanceToLight, distanceToLight).x < distanceToLight) {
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


    const float farClip = 40.0;
    vec4 res = raycast(ray_origin, ray_direction, farClip);
    if (res.x >= farClip) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 col = res.yzw;


    vec3 surface_point = ray_origin + res.x*ray_direction;
    vec3 normal = calcNormal(surface_point);

    vec3 light_source = vec3(1.0 + 2.5*sin(iTime), 10.0, 10.0);

    float shad = shading(surface_point, light_source, normal);
    shad = min(shad, castShadow(surface_point, light_source, normal));
    col *= shad;

    const float shininess = 60.0;
    const float specularStrength = 0.22;
    float spec = specular(surface_point, light_source, normal, ray_origin, shininess);
    col += specularStrength * spec;



    // Output to screen
    fragColor = vec4(col, 1.0);
}
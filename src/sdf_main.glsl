// https://www.shadertoy.com/view/sfjcDR

struct Surface {
    float d;
    vec3 n;
    vec3 diffuse;
    vec3 specular;
    float roughness;
};

const Surface nothing = Surface(1e10, vec3(0.0), vec3(0.0), vec3(0.04), 0.4);

float opSmoothUnion(float a, float b, float k) {
    k *= 4.0;
    float h = max(k-abs(a-b),0.0);
    return min(a, b) - h*h*0.25/k;
}

float sdSphere(vec3 p, float r) {
    return length(p) - r;
}

float sdPlane(vec3 p) {
    return p.y;
}

float sdRoundCone(vec3 p, float r1, float r2, float h) {
    float b = (r1-r2) / h;
    float a = sqrt(1.0 - b*b);

    vec2 q = vec2(length(p.xz), p.y);
    float k = dot(q,vec2(-b, a));
    if (k < 0.0) return length(q) - r1;
    if (k > a*h) return length(q - vec2(0.0, h)) - r2;
    return dot(q, vec2(a, b)) - r1;
}

vec3 rotateZ(vec3 p, float a) {
    float c = cos(a);
    float s = sin(a);
    return vec3(
            c * p.x + s * p.y,
            -s * p.x + c * p.y,
            p.z
    );
}

float lazycos(float angle) {
    int nsleep = 10;

    int iperiod = int(angle / 6.28318530718) % nsleep;
    if (iperiod < 3) {
        return cos(angle);
    }

    return 1.0;
}

float sdLimb(vec3 p, vec3 offset, float angle) {
    p -= offset;
    p = rotateZ(p, angle);
    return sdRoundCone(p, 0.05, 0.06, 0.1);
}

float sdLimbs(vec3 p) {
    float legL = sdLimb(p, vec3(0.13, -0.03, -0.55), 0.0);
    float legR = sdLimb(p, vec3(-0.13, -0.03, -0.55), 0.0);
    float legs = min(legL, legR);
    float handL = sdLimb(p, vec3(0.3, 0.3, -0.55), -1.5);
    float handR = sdLimb(p, vec3(-0.3, 0.3, -0.55), 1.5-0.3*lazycos(12.0*iTime));
    float hands = min(handL, handR);
    return min(hands, legs);
}

Surface sdBody(vec3 p) {
    vec3 offset = vec3(0.0, 0.35, -0.7);
    float d1 = sdSphere(p - offset, 0.35);
    float d2 = sdSphere(p - offset - vec3(0.0, 0.3, 0.0), 0.25);
    float d = opSmoothUnion(d1, d2, 0.04);
    float limbs = sdLimbs(p);
    d = opSmoothUnion(d, limbs, 0.007);

    Surface s = nothing;
    s.d = d;
    s.diffuse = vec3(0.0, 1.0, 0.0);
    s.roughness = 0.5;
    s.specular = vec3(0.1);
    return s;
}

Surface sdEye(vec3 p) {
    vec3 offset = vec3(0.0, 0.65, -0.57);
    vec3 ball = p - offset;
    float iris = length(ball + vec3(0.0, -0.05, -0.19));
    float db = sdSphere(ball, 0.2);

    Surface s = nothing;
    s.d = db;
    if (iris < 0.05) {
        s.diffuse = vec3(0.1);
    } else if (iris < 0.1) {
        s.diffuse = vec3(0.3, 0.3, 0.7);
    } else {
        s.diffuse = vec3(1.0);
    }
    s.roughness = 0.1;
    s.specular = vec3(0.8);
    return s;
}

Surface sdMonster(vec3 p) {
    p -= vec3(0.0, 0.08, 0.0);

    Surface res = sdBody(p);

    Surface eye = sdEye(p);
    if (eye.d < res.d) {
        res = eye;
    }

    return res;
}


Surface sdTotal(vec3 p) {
    Surface res = sdMonster(p);

    float dist = sdPlane(p);
    if (dist < res.d) {
        res = nothing;
        res.d = dist;
        res.roughness = 0.9;
        res.specular = vec3(0.02);
        res.diffuse = vec3(1.0, 0.0, 0.0);
    }

    return res;
}

vec3 calcNormal(in vec3 p) {
    const float e = 0.0005;
    const vec2 h = vec2(1.0, -1.0);
    return normalize(
            h.xyy * sdTotal(p + e * h.xyy).d +
            h.yyx * sdTotal(p + e * h.yyx).d +
            h.yxy * sdTotal(p + e * h.yxy).d +
            h.xxx * sdTotal(p + e * h.xxx).d
    );
}

Surface raycast(vec3 rayOrigin, vec3 rayDir) {
    float EPS = 1e-3;

    float t = 0.0;

    for (int iter = 0; iter < 200; ++iter) {
        Surface res = sdTotal(rayOrigin + t*rayDir);
        t += res.d;
        float maxDist = 20.0;
        if (t > maxDist) {
            return nothing;
        }
        if (res.d < EPS) {
            res.d = t;
            return res;
        }
    }

    return nothing;
}

vec3 shadeGGX(Surface s, vec3 L, vec3 V, vec3 lightColor) {
    const float PI = 3.14159265;

    vec3 N = normalize(s.n);
    L = normalize(L);
    V = normalize(V);

    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    if (NdotL <= 0.0 || NdotV <= 0.0) {
        return vec3(0.0);
    }

    vec3 H = normalize(V + L);
    float NdotH = clamp(dot(N, H), 0.0, 1.0);
    float LdotH = clamp(dot(L, H), 0.0, 1.0);

    float a = max(s.roughness * s.roughness, 0.002);
    float a2 = a * a;

    float d = (1.0 - NdotH * NdotH) + a2 * NdotH * NdotH;
    float D = a2 / (PI * d * d);

    float gv = sqrt(a2 + (1.0 - a2) * NdotV * NdotV);
    float gl = sqrt(a2 + (1.0 - a2) * NdotL * NdotL);
    float visibility = 0.5 / (NdotL * gv + NdotV * gl);

    float f = 1.0 - LdotH;
    float f2 = f * f;
    vec3 F = s.specular + (vec3(1.0) - s.specular) * f2 * f2 * f;

    vec3 diffuse = s.diffuse / PI;
    vec3 specular = D * F * visibility;

    return (diffuse + specular) * lightColor * NdotL;
}

float castShadow(vec3 p, vec3 normal, vec3 lightPos) {
    vec3 lightDir = lightPos - p;
    float targetDist = length(lightDir);
    vec3 L = lightDir / targetDist;

    vec3 shadowRayOrigin = p + normal * 0.002 + L * 0.005;

    if (raycast(shadowRayOrigin, L).d < targetDist - 0.01) {
        return 0.3;
    }

    return 1.0;
}


void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord/iResolution.y;

    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);

    vec3 rayOrigin = vec3(0.0, 0.5, 1.0);
    vec3 rayDir = normalize(vec3(uv - 0.5*wh, -1.0));

    Surface res = raycast(rayOrigin, rayDir);
    if (res.d >= nothing.d) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 surfacePoint = rayOrigin + res.d*rayDir;
    res.n = calcNormal(surfacePoint);
    res.roughness = clamp(res.roughness, 0.05, 1.0);

    vec3 lightPos = vec3(3.0 + 3.5*sin(iTime), 12.0, 10.0);
    vec3 lightDir = normalize(lightPos - surfacePoint);
    vec3 viewDir = -rayDir;

    float shadow = castShadow(surfacePoint, res.n, lightPos);

    vec3 baseLightColor = vec3(1.0);
    vec3 directLight = baseLightColor * shadow;

    vec3 col = shadeGGX(res, lightDir, viewDir, directLight);
    vec3 ambient = vec3(0.01);
    col += res.diffuse * ambient;

    float gamma = 2.2;
    col = pow(col, vec3(1.0 / gamma));
    fragColor = vec4(col, 1.0);
}

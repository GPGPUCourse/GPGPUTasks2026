// ABOBA: хор в цветных пиджаках. Пространственное повторение лягушки по X и Z.
// В Shadertoy вставьте этот файл во вкладку Image.
const float EMOTE_PERIOD = 1.78;

// Смокинг. Координаты заданы в пикселях референса, ось Y направлена вниз.
const ivec2 suitJacket = ivec2(0,34);
const ivec2 suitCollar = ivec2(34,34);
const ivec2 suitCollarShadow = ivec2(68,20);
const ivec2 suitShirt = ivec2(88,25);
const ivec2 suitBow = ivec2(113,27);
const vec2 suitContour[140] = vec2[140](
    // Jacket
    vec2(0.0,74.5), vec2(2.2,69.9), vec2(3.8,65.5), vec2(6.6,60.6),
    vec2(10.1,56.8), vec2(15.9,51.1), vec2(22.3,46.8), vec2(43.0,47.0),
    vec2(105.0,58.0), vec2(157.0,47.5), vec2(178.5,47.3), vec2(182.8,52.5),
    vec2(188.7,58.6), vec2(192.6,64.4), vec2(195.7,69.9), vec2(197.8,74.7),
    vec2(199.7,77.0), vec2(197.6,79.5), vec2(193.5,82.9), vec2(185.8,85.4),
    vec2(177.5,87.2), vec2(164.0,88.6), vec2(147.2,90.8), vec2(124.0,90.9),
    vec2(110.0,91.9), vec2(98.0,92.9), vec2(54.0,93.2), vec2(39.3,91.8),
    vec2(26.5,90.7), vec2(18.6,88.8), vec2(11.0,86.8), vec2(6.1,84.1),
    vec2(2.3,81.2), vec2(0.0,78.0),
    // Collar
    vec2(16.3,50.7), vec2(18.2,46.1), vec2(20.4,43.5), vec2(22.8,42.2),
    vec2(37.0,45.5), vec2(65.0,49.6), vec2(100.0,54.6), vec2(136.0,51.2),
    vec2(162.0,44.7), vec2(177.5,42.1), vec2(181.7,43.9), vec2(184.3,48.0),
    vec2(184.0,52.6), vec2(181.8,55.4), vec2(175.0,59.5), vec2(167.8,63.4),
    vec2(160.8,67.9), vec2(151.4,72.2), vec2(147.3,74.4), vec2(144.4,75.1),
    vec2(137.2,74.4), vec2(127.1,71.9), vec2(113.5,71.9), vec2(105.0,74.3),
    vec2(98.5,76.4), vec2(92.4,77.3), vec2(86.2,75.8), vec2(79.0,73.5),
    vec2(69.2,71.0), vec2(59.6,68.8), vec2(47.1,64.5), vec2(34.4,59.3),
    vec2(24.0,55.8), vec2(18.3,53.0),
    // CollarShadow
    vec2(21.0,44.8), vec2(32.2,48.2), vec2(62.0,54.9), vec2(101.0,57.2),
    vec2(148.0,52.2), vec2(178.4,42.8), vec2(181.0,44.6), vec2(180.2,48.8),
    vec2(174.6,52.4), vec2(167.3,56.1), vec2(158.1,59.2), vec2(147.8,64.0),
    vec2(133.2,66.7), vec2(113.8,68.2), vec2(99.7,68.3), vec2(88.7,66.7),
    vec2(68.9,64.4), vec2(47.1,58.8), vec2(30.2,53.7), vec2(23.3,50.4),
    // Shirt
    vec2(106.3,70.4), vec2(129.3,69.9), vec2(130.0,73.0), vec2(127.8,76.0),
    vec2(125.9,77.6), vec2(130.7,77.7), vec2(130.4,79.8), vec2(127.4,82.4),
    vec2(125.3,83.6), vec2(131.8,83.5), vec2(131.8,85.3), vec2(129.3,88.0),
    vec2(125.3,91.7), vec2(121.0,94.0), vec2(113.6,93.8), vec2(110.0,91.0),
    vec2(106.0,88.3), vec2(103.9,85.7), vec2(105.9,85.1), vec2(110.7,85.2),
    vec2(106.5,82.1), vec2(104.8,79.4), vec2(111.0,79.6), vec2(108.0,77.3),
    vec2(105.3,73.3),
    // Bow
    vec2(85.7,70.7), vec2(87.5,69.3), vec2(93.1,68.2), vec2(100.0,67.6),
    vec2(107.5,66.0), vec2(111.2,66.5), vec2(115.8,67.3), vec2(121.2,67.0),
    vec2(127.2,65.8), vec2(132.6,65.0), vec2(139.0,65.2), vec2(144.9,66.3),
    vec2(148.1,68.3), vec2(150.3,70.4), vec2(148.7,72.1), vec2(145.3,72.9),
    vec2(140.7,72.7), vec2(133.8,71.2), vec2(128.8,70.9), vec2(124.6,71.8),
    vec2(120.0,71.3), vec2(112.3,71.4), vec2(108.0,72.4), vec2(104.2,74.4),
    vec2(96.7,75.5), vec2(91.0,75.2), vec2(87.1,73.7)
);

float spritePixel;  // размер экранного пикселя в координатах текущей фигуры

// Расстояние измеряем в плоскости фигуры или пола, пересечения считаем в координатах контура.
void accumulateEdge(vec2 p, vec2 a, vec2 b, mat2 toPlane, inout float distSq, inout bool inside)
{
    vec2 edge = b-a;
    vec2 offset = p-a;
    vec2 planeEdge = toPlane*edge;
    vec2 planeOffset = toPlane*offset;
    float h = clamp(dot(planeOffset,planeEdge)/max(dot(planeEdge,planeEdge),1e-8),0.0,1.0);
    vec2 delta = planeOffset-h*planeEdge;
    distSq = min(distSq,dot(delta,delta));
    if ((a.y>p.y) != (b.y>p.y)) {
        if (p.x < a.x+edge.x*offset.y/edge.y) inside = !inside;
    }
}

float suitPath(vec2 p, ivec2 path, mat2 toPlane)
{
    float d2 = 1e8;
    bool inside = false;
    vec2 a = suitContour[path.x + path.y - 1];
    for (int k = 0; k < path.y; ++k) {
        vec2 b = suitContour[path.x + k];
        accumulateEdge(p,a,b,toPlane,d2,inside);
        a = b;
    }
    return (inside ? -1.0 : 1.0)*sqrt(d2);
}

float suitPath(vec2 p, ivec2 path)
{
    return suitPath(p,path,mat2(1.0));
}

float suitCover(float d)
{
    float aa=max(0.50,0.48*spritePixel);
    return 1.0-smoothstep(-aa,aa,d);
}

void suitOver(inout vec4 col, vec3 ink, float alpha)
{
    float outAlpha = alpha + col.a*(1.0-alpha);
    col.rgb = (alpha*ink + (1.0-alpha)*col.a*col.rgb)/max(outAlpha,1e-5);
    col.a = outAlpha;
}

float suitLine(vec2 p,vec2 a,vec2 b,float r)
{
    vec2 ab = b-a;
    return length(p-a-ab*clamp(dot(p-a,ab)/dot(ab,ab),0.0,1.0))-r;
}

// Открывая пасть, лягушка опускает центр воротника. Концы остаются на плечах.
vec2 suitCollarPoint(vec2 p, float drop)
{
    return p-vec2(0.0,drop*(1.0-smoothstep(9.0,91.0,abs(p.x-111.0))));
}

void drawSuit(inout vec4 col, vec2 p, float collarDrop, vec3 fabric)
{
    if (p.y<39.0 || p.y>94.0 || p.x< -1.0 || p.x>201.0) return;
    float jacket = suitCover(suitPath(p,suitJacket));
    vec2 q = suitCollarPoint(p,collarDrop);

    float shoulder = smoothstep(0.0,90.0,abs(p.x-102.0));
    float cloth = 0.151 + 0.053*shoulder + 0.008*sin(0.20*p.x+0.46*p.y);
    float fold = min(suitLine(p,vec2(32,58),vec2(25,77),0.65),
                     suitLine(p,vec2(168,62),vec2(183,81),0.50));
    cloth -= 0.032*exp(-0.17*max(fold,0.0)*max(fold,0.0));
    float light = 0.94+2.6*(cloth-0.16)-0.12*smoothstep(45.0,93.0,p.y);
    suitOver(col,fabric*light,jacket);

    float collar = suitCover(suitPath(q,suitCollar));
    float shade = suitCover(suitPath(q,suitCollarShadow));
    float rightShade = smoothstep(54.0,179.0,q.x);
    vec3 linen = mix(vec3(0.928,0.923,0.932),vec3(0.80,0.786,0.818),0.63*rightShade);
    linen = mix(linen,vec3(0.69,0.68,0.692),shade*(0.47+0.36*rightShade));
    suitOver(col,linen,collar);

    float shirt = suitCover(suitPath(q,suitShirt))*jacket;
    vec3 bib = mix(vec3(0.916,0.911,0.921),vec3(0.79,0.785,0.795),
                   0.63*smoothstep(109.0,130.0,q.x));
    float tuck = min(suitLine(q,vec2(106,78.5),vec2(114,80.3),0.2),
                     suitLine(q,vec2(107,84.8),vec2(116,86.3),0.20));
    bib *= 1.0-0.11*suitCover(tuck);
    vec2 button = vec2(116.4,74.6);
    float buttons = length((q-button)/vec2(1.85,0.97));
    buttons = min(buttons,length((q-vec2(115.8,81.2))/vec2(1.55,1.11)));
    buttons = min(buttons,length((q-vec2(117.4,87.8))/vec2(1.64,1.02)));
    bib = mix(bib,vec3(0.35,0.315,0.33),1.0-smoothstep(0.55,1.35,buttons));
    suitOver(col,bib,shirt);

    float bow = suitCover(suitPath(q,suitBow))*jacket;
    float knot = exp(-0.030*dot(q-vec2(116,69),q-vec2(116,69)));
    float silk = 0.178 + 0.042*knot + 0.023*sin(0.75*q.y+0.06*q.x);
    suitOver(col,vec3(silk,silk*0.965,silk),bow);
}


// Контур каждой позы снят с референса. Координаты заданы в четвертях пикселя.
const int HEAD_N = 82;
const int HEAD_POINTS[492] = int[](
    // Поза 0, кадр 0.
    134226,133203,131158,126043,119907,112748,104567,101508,92307,86180,81078,69834,
    58591,40181,14605,4389,4414,4440,4466,9613,12712,7619,478,504,
    4626,8747,25155,48731,61041,74374,85658,90796,101053,110284,115417,123620,
    127725,129781,134906,142077,144126,162558,163581,167674,173813,178925,188132,191193,
    197324,205501,211628,218778,226950,235121,241243,246339,250411,252434,261624,258526,
    266691,266664,263565,262514,262488,258366,254245,250125,241909,237791,233674,228534,
    221348,219283,211076,206967,200812,190563,182363,179286,177235,177234,
    // Поза 1, кадр 9.
    130138,129115,126046,116835,107626,105587,98429,91273,87191,84135,80056,68811,
    56543,39156,17674,6433,4408,4433,4458,7555,12700,8629,4558,487,
    512,4631,8750,25156,46681,57965,66176,78481,84641,89775,99003,103109,
    106190,110293,120538,125661,126686,131806,132829,134874,145109,154318,178885,196283,
    212655,229025,243345,260736,274029,279129,289348,291374,291351,295424,299495,296398,
    299445,295324,295299,295274,291153,283960,280865,269578,262388,255199,242891,235704,
    223399,213143,204937,198781,189555,180330,169059,152670,148571,147546,
    // Поза 2, кадр 21.
    149602,148579,144486,138347,131186,119931,111749,103570,97440,88240,79041,65748,
    55528,29949,12563,4394,4418,4442,4467,8589,12710,8639,2521,498,
    4618,5666,15929,41551,55908,68216,86667,96924,107180,127674,138951,147153,
    155354,163553,171750,174825,175850,181994,181993,184038,187105,192218,196305,204487,
    216762,221868,230044,235147,247416,254564,256591,261689,265762,266762,269810,267737,
    267711,270758,270733,270707,273754,268610,266538,263443,258301,250088,243924,238785,
    235696,229536,222354,216197,210043,204914,200811,195686,191587,190562,
    // Поза 3, кадр 34.
    155786,150667,137357,123026,115864,104608,99497,89268,80064,70862,62685,49390,
    28927,13586,4389,4409,4430,4452,4474,8592,12710,8636,4562,488,
    510,4627,7719,16954,38477,54878,67183,77438,95884,105112,125603,146092,
    156340,163514,165567,167617,167618,175810,176833,181951,189114,195252,203436,209571,
    215704,223884,233086,242287,251486,259661,269882,284199,291347,291326,295400,291282,
    295356,291238,287120,287098,282980,278862,270649,266533,255250,249087,241902,234717,
    225486,221376,215220,208041,201888,188568,179346,174221,172171,172170,
    // Поза 4, кадр 44.
    126054,125031,122986,116847,109686,103550,100489,96405,87203,82098,75971,62677,
    50409,28926,12564,4394,4418,4442,4466,8587,12708,8637,3542,494,
    3590,4638,12852,29258,49759,58995,69253,81558,90789,98995,105151,115402,
    123602,128729,132830,136929,137954,153314,153313,155358,159449,168658,177866,183999,
    189107,194213,208534,233093,247411,258655,266826,274996,283166,287238,283118,291286,
    287165,287140,287115,287090,282970,278850,274730,269588,262398,254185,249045,240835,
    230578,218275,211093,206985,196734,186486,175215,162922,157799,156774,
    // Поза 5, кадр 54.
    124002,122979,116838,111723,106609,102522,98436,90257,87198,83118,78015,65745,
    53476,35065,16655,4389,4412,4436,4461,8581,12702,9655,4559,488,
    512,4631,9773,25155,43608,57963,67197,77454,85662,94891,102072,106178,
    111307,116433,122582,125657,126682,143066,144089,149206,154321,171723,186050,203448,
    219819,234142,247438,257661,267883,275032,283203,286253,291351,291328,295400,291279,
    291255,291230,292229,295277,287060,283964,278821,273679,266489,258276,248017,241855,
    232622,218270,211089,202884,196730,187505,181355,176230,174179,173154
);
const vec3 SKIN_FIT[36] = vec3[](
    vec3(131.12,187.70,79.94),vec3(-33.07,-31.18,-26.46),vec3(-31.80,-35.62,-27.14),vec3(-27.97,-27.78,-24.50),vec3(30.38,22.76,16.40),vec3(-35.94,-43.66,-32.34),
    vec3(126.62,182.80,75.96),vec3(-35.11,-36.82,-29.07),vec3(-30.83,-38.88,-28.21),vec3(-33.94,-36.67,-27.45),vec3(8.35,-1.82,-1.33),vec3(-18.78,-31.46,-20.14),
    vec3(122.90,179.99,72.85),vec3(-37.72,-37.75,-29.02),vec3(-29.25,-31.18,-23.71),vec3(-14.50,-16.07,-10.24),vec3(8.40,4.50,4.49),vec3(-10.80,-12.94,-7.73),
    vec3(129.29,185.99,77.97),vec3(-38.12,-40.25,-30.64),vec3(-26.46,-28.26,-23.39),vec3(-50.40,-52.82,-37.31),vec3(6.59,-0.19,3.04),vec3(-24.19,-25.92,-21.67),
    vec3(126.18,183.81,75.94),vec3(-33.45,-34.41,-25.64),vec3(-25.50,-26.71,-20.94),vec3(-27.71,-29.09,-21.55),vec3(15.27,11.95,12.71),vec3(-16.50,-16.79,-14.15),
    vec3(125.25,181.37,75.04),vec3(-36.57,-37.84,-28.69),vec3(-31.64,-39.72,-28.01),vec3(-36.31,-35.87,-27.21),vec3(-4.87,-7.21,-9.10),vec3(-23.99,-35.07,-21.57)
);

vec2 headPoint(int pose, int i)
{
    int bits = HEAD_POINTS[pose*HEAD_N+i];
    return 0.25*vec2(bits & 1023,bits >> 10);
}

vec3 skinTone(int pose, vec2 p)
{
    vec2 q = (p-vec2(100,32))/vec2(100,43);
    int i = 6*pose;
    return (SKIN_FIT[i]+q.x*SKIN_FIT[i+1]+q.y*SKIN_FIT[i+2]
           +q.x*q.x*SKIN_FIT[i+3]+q.x*q.y*SKIN_FIT[i+4]+q.y*q.y*SKIN_FIT[i+5])/255.0;
}

// Расстояние до контура и правило чётности задают силуэт головы.
float headDistance(vec2 p, int poseA, int poseB, float t, mat2 toPlane)
{
    vec2 last = mix(headPoint(poseA,HEAD_N-1),headPoint(poseB,HEAD_N-1),t);
    float distSq = 1e5;
    bool inside = false;
    for (int i=0; i<HEAD_N; ++i) {
        vec2 next = mix(headPoint(poseA,i),headPoint(poseB,i),t);
        accumulateEdge(p,last,next,toPlane,distSq,inside);
        last = next;
    }
    return sqrt(distSq)*(inside ? -1.0 : 1.0);
}

void drawHead(inout vec4 col, vec2 p, int poseA, int poseB, float t)
{
    float d = headDistance(p,poseA,poseB,t,mat2(1.0));
    vec3 skin = mix(skinTone(poseA,p),skinTone(poseB,p),t);
    skin = clamp(skin,vec3(0.29,0.46,0.15),vec3(0.605,0.824,0.392));
    // По краю щеки видна узкая более тёмная полоса.
    skin *= 1.0-0.055*exp(-abs(d)/2.0);
    float aa=max(0.42,0.48*spritePixel);
    float coverage = 1.0-smoothstep(-aa,aa,d);
    float alpha = coverage+col.a*(1.0-coverage);
    col.rgb = (skin*coverage+col.rgb*col.a*(1.0-coverage))/max(alpha,0.00001);
    col.a = alpha;
}

// Координаты в пикселях исходного спрайта, y направлена вниз.
float eyeOutline(vec2 p, const vec2 vertices[24])
{
    float distance2 = 1e7;
    bool inside = false;
    vec2 a = 0.5*(vertices[23]+vertices[0]);
    for (int i=0; i<24; ++i) {
        vec2 v=vertices[i], w=vertices[(i+1)%24];
        vec2 b=0.5*(v+w);
        vec2 mid=0.25*(a+2.0*v+b);
        for (int halfArc=0; halfArc<2; ++halfArc) {
            vec2 end=halfArc==0 ? mid:b;
            vec2 edge=end-a;
            float along=clamp(dot(p-a,edge)/max(dot(edge,edge),0.00001),0.0,1.0);
            vec2 d=p-a-edge*along;
            distance2=min(distance2,dot(d,d));
            if ((a.y>p.y)!=(end.y>p.y) && p.x<a.x+(p.y-a.y)*edge.x/edge.y)
                inside=!inside;
            a=end;
        }
    }
    return sqrt(distance2)*(inside ? -1.0 : 1.0);
}

float eyeStroke(vec2 p, vec2 a, vec2 ctrl, vec2 b) {
    float d=1e5;
    vec2 start=a;
    for (int i=1; i<=5; ++i) {
        float t=float(i)/5.0;
        vec2 end=mix(mix(a,ctrl,t),mix(ctrl,b,t),t);
        vec2 v=end-start;
        d=min(d,length(p-start-v*clamp(dot(p-start,v)/dot(v,v),0.0,1.0)));
        start=end;
    }
    return d;
}
const vec2 eyeLSclera[24] = vec2[24](
    vec2(107.4,22.8), vec2(106.9,27.3), vec2(104.4,31.1), vec2(101.4,34.1),
    vec2(97.2,35.0), vec2(93.4,35.0), vec2(90.2,34.7), vec2(87.2,34.0),
    vec2(84.0,33.5), vec2(80.8,32.2), vec2(77.8,30.0), vec2(75.3,26.8),
    vec2(73.3,22.8), vec2(73.0,18.2), vec2(74.9,14.0), vec2(78.9,11.6),
    vec2(83.3,11.0), vec2(87.0,11.0), vec2(90.2,11.1), vec2(93.1,12.0),
    vec2(95.9,12.9), vec2(99.0,14.0), vec2(103.0,15.4), vec2(106.1,18.6));

const vec2 eyeLPupil[24] = vec2[24](
    vec2(98.0,22.2), vec2(98.7,24.4), vec2(98.0,26.6), vec2(96.9,28.7),
    vec2(94.9,30.0), vec2(92.5,30.0), vec2(90.4,30.0), vec2(88.5,29.2),
    vec2(86.9,28.3), vec2(86.0,26.6), vec2(85.5,25.0), vec2(85.0,23.6),
    vec2(84.6,22.2), vec2(83.8,20.4), vec2(82.0,17.3), vec2(82.4,14.2),
    vec2(85.9,14.4), vec2(88.5,15.0), vec2(90.4,15.1), vec2(92.0,16.4),
    vec2(93.4,17.1), vec2(94.7,17.9), vec2(96.0,19.0), vec2(97.6,20.2));

const vec2 eyeLGlint[24] = vec2[24](
    vec2(95.9,22.9), vec2(96.0,23.7), vec2(95.8,24.6), vec2(95.2,25.3),
    vec2(94.5,25.9), vec2(93.6,26.0), vec2(92.8,25.9), vec2(92.1,25.6),
    vec2(91.5,25.0), vec2(91.1,24.6), vec2(90.6,24.1), vec2(90.1,23.6),
    vec2(90.0,22.9), vec2(89.6,22.0), vec2(89.6,21.0), vec2(90.2,20.3),
    vec2(91.2,20.0), vec2(92.0,20.0), vec2(92.8,20.0), vec2(93.5,20.1),
    vec2(94.1,20.6), vec2(94.6,21.1), vec2(95.1,21.6), vec2(95.6,22.1));

const vec2 eyeRSclera[24] = vec2[24](
    vec2(155.1,22.4), vec2(155.5,26.9), vec2(152.5,30.3), vec2(149.4,32.9),
    vec2(145.2,33.4), vec2(142.0,34.0), vec2(138.9,34.0), vec2(136.0,33.1),
    vec2(132.8,33.0), vec2(129.3,32.1), vec2(125.6,30.1), vec2(122.0,27.0),
    vec2(121.1,22.4), vec2(124.0,18.5), vec2(126.3,15.2), vec2(129.1,12.6),
    vec2(132.3,11.0), vec2(135.5,10.0), vec2(138.9,10.0), vec2(142.1,10.5),
    vec2(145.4,11.1), vec2(148.5,12.9), vec2(151.6,15.1), vec2(154.6,18.2));

const vec2 eyeRPupil[24] = vec2[24](
    vec2(149.9,21.7), vec2(150.0,23.3), vec2(150.9,25.6), vec2(150.5,28.0),
    vec2(148.5,29.1), vec2(146.3,29.1), vec2(144.3,28.8), vec2(142.6,27.9),
    vec2(141.7,26.3), vec2(140.3,25.8), vec2(138.8,24.9), vec2(138.2,23.4),
    vec2(138.2,21.7), vec2(138.0,20.1), vec2(138.2,18.2), vec2(138.2,15.6),
    vec2(140.7,15.5), vec2(142.2,14.0), vec2(144.3,14.0), vec2(146.1,15.1),
    vec2(147.5,16.1), vec2(148.3,17.7), vec2(149.0,19.0), vec2(149.1,20.4));

const vec2 eyeRGlint[24] = vec2[24](
    vec2(146.6,23.1), vec2(146.9,23.9), vec2(146.7,24.8), vec2(146.1,25.4),
    vec2(145.5,25.9), vec2(144.6,26.0), vec2(143.9,26.0), vec2(143.1,26.0),
    vec2(142.3,25.7), vec2(142.0,25.0), vec2(141.8,24.3), vec2(141.3,23.8),
    vec2(141.1,23.1), vec2(141.0,22.3), vec2(141.1,21.5), vec2(141.6,20.9),
    vec2(142.2,20.3), vec2(143.0,20.0), vec2(143.9,20.0), vec2(144.6,20.2),
    vec2(145.2,20.8), vec2(145.7,21.2), vec2(146.0,21.9), vec2(146.1,22.5));
const vec4 eyeLBasis[6] = vec4[6](
    vec4(1.000,0.000,0.000,1.000),
    vec4(0.984,0.036,-0.085,0.729),
    vec4(1.023,0.021,-0.080,1.101),
    vec4(0.904,-0.116,-0.086,0.765),
    vec4(1.006,0.003,-0.088,0.997),
    vec4(0.982,-0.001,-0.031,0.775));

const vec2 eyeLOffset[6] = vec2[6](
    vec2(0.000,0.000),
    vec2(-0.853,-3.821),
    vec2(-1.287,2.225),
    vec2(-2.342,-3.792),
    vec2(-2.275,-0.046),
    vec2(-0.991,-3.350));

const vec4 eyeRBasis[6] = vec4[6](
    vec4(1.000,0.000,0.000,1.000),
    vec4(0.968,-0.031,-0.048,0.750),
    vec4(0.996,0.019,-0.090,1.141),
    vec4(0.919,0.092,-0.199,0.624),
    vec4(1.048,-0.006,-0.134,0.995),
    vec4(0.969,-0.009,-0.061,0.776));

const vec2 eyeROffset[6] = vec2[6](
    vec2(0.000,0.000),
    vec2(-1.552,-3.677),
    vec2(-1.082,2.456),
    vec2(-2.098,-4.614),
    vec2(-0.799,-0.049),
    vec2(-1.462,-3.260));

vec2 eyeMapPose(vec2 p, bool left, int a, int b, float blend) {
    vec2 origin=left ? vec2(91.5,23.5) : vec2(138.5,22.5);
    vec4 basis=left ? mix(eyeLBasis[a],eyeLBasis[b],blend) : mix(eyeRBasis[a],eyeRBasis[b],blend);
    vec2 offset=left ? mix(eyeLOffset[a],eyeLOffset[b],blend) : mix(eyeROffset[a],eyeROffset[b],blend);
    return origin+inverse(mat2(basis.xy,basis.zw))*(p-origin-offset);
}

void drawEyes(inout vec4 col, vec2 p, int poseA, int poseB, float blend)
{
    if (p.x<58.0 || p.x>168.0 || p.y<3.0 || p.y>48.0) return;
    vec2 l=eyeMapPose(p,true,poseA,poseB,blend);
    vec2 r=eyeMapPose(p,false,poseA,poseB,blend);

    float leftFold=eyeStroke(l,vec2(68.6,35.4),vec2(81.1,41.2),vec2(100.6,39.3));
    leftFold=min(leftFold,eyeStroke(l,vec2(100.6,39.3),vec2(109.9,39.6),vec2(111.6,30.2)));
    float rightFold=eyeStroke(r,vec2(135.8,37.1),vec2(155.4,42.0),vec2(163.6,30.35));
    float fold=min(leftFold-0.52,rightFold-0.58);
    col.rgb=mix(col.rgb,vec3(0.105,0.125,0.077),1.0-smoothstep(-0.44,0.64,fold));

    vec2 bridgeMid=(l+r)*0.5;
    float bridge=eyeStroke(bridgeMid,vec2(106.3,18.9),vec2(112.6,27.0),vec2(121.0,27.7))-1.21;
    col.rgb=mix(col.rgb,vec3(0.067,0.066,0.063),1.0-smoothstep(-0.42,0.61,bridge));
    for (int i=0;i<2;++i) {
        bool left=(i==0);
        vec2 q=left ? l:r;
        float d=left ? eyeOutline(q,eyeLSclera) : eyeOutline(q,eyeRSclera);
        float rim=left ? 1.38+2.75*smoothstep(94.0,108.0,q.x)*smoothstep(12.0,25.0,q.y)
                       : 1.09+1.82*(1.0-smoothstep(122.0,143.0,q.x))*smoothstep(13.0,28.0,q.y);
        float ink=1.0-smoothstep(-0.45,0.63,d-rim);
        col.rgb=mix(col.rgb,vec3(0.10,0.099,0.105),ink);
        float white=1.0-smoothstep(-0.65,0.65,d);
        vec3 enamel=mix(vec3(0.73,0.723,0.74),vec3(0.905,0.904,0.910),smoothstep(0.0,2.0,-d));
        col.rgb=mix(col.rgb,enamel,white);

        float pup=left ? eyeOutline(q,eyeLPupil) : eyeOutline(q,eyeRPupil);
        vec3 graphite=mix(vec3(0.33,0.319,0.339),vec3(0.128,0.123,0.133),smoothstep(0.0,1.5,-pup));
        col.rgb=mix(col.rgb,graphite,1.0-smoothstep(-0.55,0.60,pup));
        float glint=left ? eyeOutline(q,eyeLGlint) : eyeOutline(q,eyeRGlint);
        col.rgb=mix(col.rgb,vec3(0.89,0.885,0.902),1.0-smoothstep(-0.60,0.65,glint));
    }
}

// Пять контуров рта, по шесть опорных поз. Координаты взяты из GIF.
// Края каждого контура хранятся с точностью до половины исходного пикселя.
const ivec2 mouthRange[30] = ivec2[30](
ivec2(35,190),ivec2(40,187),ivec2(86,165),ivec2(55,126),ivec2(127,174),
ivec2(39,182),ivec2(43,174),ivec2(84,153),ivec2(56,125),ivec2(126,168),
ivec2(34,183),ivec2(39,178),ivec2(83,159),ivec2(52,123),ivec2(125,170),
ivec2(56,175),ivec2(74,164),ivec2(106,143),ivec2(65,126),ivec2(132,169),
ivec2(39,182),ivec2(44,177),ivec2(86,159),ivec2(53,122),ivec2(123,174),
ivec2(39,182),ivec2(44,175),ivec2(83,146),ivec2(57,125),ivec2(126,169)
);
const int mouthEdges[450] = int[450](
22102,24398,26188,27980,29273,30307,31336,31852,31337,30310,28255,25421,23110,20809,19789,
23130,23641,24668,25698,26469,27754,27752,28782,28782,29288,27238,24669,23124,22097,20817,
28784,28784,28784,29041,29298,29555,30069,29298,29298,28784,27756,27242,26214,25700,25700,
18247,19012,20036,21064,22606,23378,24150,25178,26204,26206,26204,25688,25690,25184,24929,
23130,23640,24920,25176,25689,25692,25692,25178,24150,23632,22345,20548,19778,18502,18247,
20303,23359,26428,30268,33351,35406,36946,36948,36948,35922,33870,29252,23097,18236,16705,
19789,21066,23628,26704,29778,31828,33367,33368,33366,32854,31316,28238,26186,20554,19532,
30583,31093,31848,32356,32870,32874,32876,32878,32368,32368,32370,31860,31348,30580,30069,
14906,15416,15928,16442,17470,17984,18755,19524,20552,20554,20553,20038,20038,19530,19275,
18247,18502,18758,19526,20038,20038,20038,19782,19524,18753,18237,16952,16438,15926,14906,
23130,24660,26192,27218,28765,30313,30829,30318,29804,28781,27238,25690,25170,24658,22873,
23130,23130,23644,24672,26985,28784,29298,29298,28784,28784,27242,25443,23644,22873,22873,
29298,29298,29555,29298,29298,29298,29298,29041,28527,28784,27756,27499,26728,26214,26214,
20303,20556,21578,22606,23122,24662,26204,27234,27748,28006,27236,27232,26208,25696,25186,
25186,25696,25952,26720,26720,27234,27236,26722,26720,25690,24144,22862,21836,21580,20560,
25443,26208,28251,29270,31316,32846,35396,36416,36412,33852,30794,28238,26192,23636,22616,
27242,27752,27748,28258,29280,30810,32849,32846,32586,30794,28762,27228,26206,25183,24929,
30840,31350,31350,31862,32374,31864,31862,31862,31860,30836,30834,30578,30321,29808,29298,
20817,21582,21582,21070,20042,19526,19010,17984,16954,15928,15414,14902,14132,13876,13621,
13621,13876,14132,14388,14900,14900,15416,16958,17986,18502,19528,19530,19530,19530,19275,
21331,22861,24904,26702,29278,30310,31338,31852,31340,30826,29283,25172,23114,21318,19532,
21845,21588,22359,24672,27242,28527,29555,29812,29812,29041,27499,25186,21845,21074,20560,
29041,29041,29041,29298,29555,29812,29812,29812,29555,29041,28270,27756,27242,26471,26214,
17733,17988,20548,21574,23118,23636,25177,26204,26720,27232,26718,26712,25688,25696,25443,
23644,24664,25176,25688,26202,26206,26206,25692,24917,23632,21578,20548,19522,17474,17219,
20046,23109,26945,30272,33100,34898,35926,36440,36440,35414,33362,29770,24382,19265,17990,
21074,22608,24144,27220,30294,31834,32858,32858,32858,32088,30806,28242,26702,21068,20303,
30326,31090,31593,31848,32362,32622,32878,31856,31858,31859,31861,31862,31606,31350,30840,
15420,16186,17468,17982,18498,19524,20038,20552,21580,21580,21580,21066,20554,20557,20303,
19018,19528,19784,20552,21062,21066,21068,21066,20550,19522,19262,17978,17722,17468,16448
);

vec2 mouthKnot(int row, int i)
{
    int bits = mouthEdges[row*15 + clamp(i,0,14)];
    return 0.5 * vec2(bits & 255, bits >> 8);
}

vec2 mouthSample(int row, float u)
{
    float t = acos(clamp(1.0-2.0*u,-1.0,1.0))*4.4563384; // 14 / pi
    int i = min(13,int(t));
    float f = clamp(t-float(i),0.0,1.0);
    vec2 a = mouthKnot(row,i-1), b = mouthKnot(row,i);
    vec2 c = mouthKnot(row,i+1), d = mouthKnot(row,i+2);
    return b+0.5*f*((c-a)+f*((2.0*a-5.0*b+4.0*c-d)+f*(3.0*b-3.0*c+d-a)));
}

// Возвращает покрытие, глубину внутри контура и положение от верхнего края к нижнему.
vec3 mouthShape(vec2 p, int layer, int poseA, int poseB, float blend)
{
    int a=5*poseA+layer, b=5*poseB+layer;
    vec2 lim=mix(vec2(mouthRange[a]),vec2(mouthRange[b]),blend);
    float u=(p.x-lim.x)/(lim.y-lim.x);
    vec2 edge=mix(mouthSample(a,u),mouthSample(b,u),blend);
    float d = min(min(p.x-lim.x,lim.y-p.x), min(p.y-edge.x,edge.y-p.y));
    float aa=max(0.42,0.65*spritePixel);
    return vec3(smoothstep(-aa,aa,d), d, clamp((p.y-edge.x)/max(0.05,edge.y-edge.x),0.0,1.0));
}

void drawMouth(inout vec4 col, vec2 p, int poseA, int poseB, float blend)
{
    if (p.x<31.0 || p.x>192.0 || p.y<21.0 || p.y>75.0) return;
    vec3 lip=mouthShape(p,0,poseA,poseB,blend);
    vec3 gap=mouthShape(p,1,poseA,poseB,blend);
    vec3 tongue=mouthShape(p,2,poseA,poseB,blend);
    float closed=mix(float(poseA==2 || poseA==4),float(poseB==2 || poseB==4),blend);
    float tongueOn=mix(float(poseA==1 || poseA==3 || poseA==5),
                       float(poseB==1 || poseB==3 || poseB==5),blend);

    vec3 lipColor=mix(vec3(0.83,0.51,0.22),vec3(0.64,0.43,0.18),
                      0.24+0.72*smoothstep(0.48,1.0,lip.z));
    lipColor *= 0.84+0.16*smoothstep(-0.05,1.6,lip.y);
    float seam = closed*(1.0-smoothstep(0.02,0.12,abs(lip.z-0.52)));
    lipColor = mix(lipColor,vec3(0.44,0.24,0.09),0.48*seam);
    col=mix(col,vec4(lipColor,1.0),lip.x);

    vec3 cavity=mix(vec3(0.42,0.023,0.042),vec3(0.557,0.051,0.079),
                    smoothstep(0.3,2.4,gap.y));
    col=mix(col,vec4(cavity,1.0),gap.x*(1.0-closed));
    col=mix(col,vec4(0.69,0.068,0.137,1.0),gap.x*tongue.x*tongueOn);

    // Характерные чёрные складки между глазами и верхней губой.
    float left=mouthShape(p,3,poseA,poseB,blend).x;
    float right=mouthShape(p,4,poseA,poseB,blend).x;
    col=mix(col,vec4(0.016,0.016,0.011,1.0),max(left,right));
}

// Две соседние позы и независимые доли перехода для головы и губ.
void poseAt(float t, out int a, out int b, out float head, out float mouth)
{
    if (t < 0.205) {
        a=0; b=1; head=smoothstep(0.018,0.178,t); mouth=smoothstep(0.028,0.177,t);
    } else if (t < 0.405) {
        a=1; b=2; head=smoothstep(0.225,0.402,t); mouth=smoothstep(0.230,0.347,t);
    } else if (t < 0.682) {
        a=2; b=3; head=smoothstep(0.438,0.680,t); mouth=smoothstep(0.531,0.658,t);
    } else if (t < 0.875) {
        a=3; b=4; head=smoothstep(0.699,0.865,t); mouth=smoothstep(0.703,0.797,t);
    } else if (t < 1.080) {
        a=4; b=5; head=smoothstep(0.903,1.057,t); mouth=smoothstep(0.943,1.060,t);
    } else {
        a=5; b=0; head=smoothstep(1.112,1.307,t); mouth=smoothstep(1.115,1.269,t);
    }
}

float paperGrain(vec2 cell)
{
    vec3 q = fract(cell.xyx*vec3(0.1031,0.1030,0.0973));
    q += dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}

// Равномерная сетка на плоскости XZ. Две половины разделены проходом.
const int ROWS = 45;
const float ROW_STEP = 1.02;
const float COL_STEP = 1.91;
const float FIRST_Z = 2.48;
const float FOCAL = 1.04;
const float CAMERA_Y = 2.46;
const float HORIZON = 0.54;
const float WIDTH = 1.75;
const float HEIGHT = WIDTH*93.0/200.0;

struct FrogPose {
    int fromFrame;
    int toFrame;
    float headBlend;
    float mouthBlend;
    float collarDrop;
};

FrogPose animatedPose(float time)
{
    const float collarDrops[6] = float[](0.0,5.6,1.5,4.9,2.5,4.9);
    FrogPose pose;
    poseAt(mod(time,EMOTE_PERIOD), pose.fromFrame, pose.toFrame, pose.headBlend, pose.mouthBlend);
    pose.collarDrop = mix(collarDrops[pose.fromFrame], collarDrops[pose.toFrame], pose.headBlend);
    return pose;
}

float rowDepth(int row)
{
    return FIRST_Z + float(row)*ROW_STEP;
}

const vec3 FABRICS[8] = vec3[](
    vec3(0.81,0.23,0.43), vec3(0.09,0.64,0.63),
    vec3(0.19,0.53,0.34), vec3(0.97,0.61,0.17),
    vec3(0.92,0.34,0.24), vec3(0.25,0.44,0.86),
    vec3(0.60,0.37,0.85), vec3(0.20,0.61,0.82)
);

int jacketIndex(int column, int row)
{
    // mod оставляет индекс в 0..7, в том числе для отрицательных колонок слева.
    int stride = (row % 2 == 0) ? 3 : 5;
    int shift = row*(row+1)/2 + 2*(row % 3);
    return int(mod(float(stride*column + shift), 8.0));
}

float aisleEdge(int row)
{
    return 0.265 + 0.13*float(row % 2);
}

// Номер колонки и локальный X внутри одной ячейки ряда.
bool repeatRow(float x, int row, out int column, out float localX)
{
    float inBank = abs(x)-aisleEdge(row);
    int slot = int(floor(inBank/COL_STEP));
    column = x < 0.0 ? -slot-1 : slot;
    localX = sign(x)*(mod(inBank,COL_STEP)-0.5*COL_STEP);
    return inBank >= 0.0;
}

float haze(float z)
{
    return 1.0-exp(-0.057*max(z-FIRST_Z,0.0));
}

const vec3 MIST = vec3(0.77,0.83,0.95);

// Смещение тени в плоскости XZ на единицу высоты. Свет спереди и справа.
const vec2 SHADOW_SLOPE = vec2(-1.66,0.97);
const mat2 SPRITE_TO_FLOOR = mat2(1.0, 0.0, -SHADOW_SLOPE.x, -SHADOW_SLOPE.y);
const mat2 FLOOR_TO_SPRITE = mat2(1.0, 0.0, -SHADOW_SLOPE.x/SHADOW_SLOPE.y, -1.0/SHADOW_SLOPE.y);
const vec3 UMBRA = vec3(0.55,0.54,0.52);

float contactDistanceX(float x, int row)
{
    float bankX = abs(x)-aisleEdge(row);
    float slot = max(0.0,floor(bankX/COL_STEP));
    return bankX-(slot+0.5)*COL_STEP;
}

// Тот же внешний контур, что и у видимой лягушки, в координатах 200 × 93.
float frogShadowDistance(vec2 p, FrogPose pose)
{
    float d = 1000.0;
    if (p.y<84.0) {
        d = headDistance(p, pose.fromFrame, pose.toFrame, pose.headBlend, SPRITE_TO_FLOOR);
    }
    if (p.y>35.0) {
        d = min(d, suitPath(p, suitJacket, SPRITE_TO_FLOOR));
        vec2 collarP = suitCollarPoint(p, pose.collarDrop);
        d = min(d, suitPath(collarP, suitCollar, SPRITE_TO_FLOOR));
    }
    return d;
}

// Четыре смещённых отсчёта берём только в полутени. Они смягчают в том числе
// узкие выемки на стыке головы и плеча, где сходятся несколько контуров.
float softSilhouette(vec2 p, FrogPose pose, float edge)
{
    float d = frogShadowDistance(p, pose);
    if (d <= -edge) return 1.0;
    if (d >= edge) return 0.0;
    const vec2 offsets[4] = vec2[](vec2(0.53,0.22),vec2(-0.22,0.53),vec2(-0.53,-0.22),vec2(0.22,-0.53));
    float span = 0.43*edge;
    float coverage = 0.0;
    for (int i=0; i<4; ++i) {
        vec2 q = p + FLOOR_TO_SPRITE*(edge*offsets[i]);
        float sampleD = frogShadowDistance(q, pose);
        coverage += 1.0-smoothstep(-span,span,sampleD);
    }
    return 0.25*coverage;
}

// Луч от точки пола к свету пересекает плоскость каждого возможного ряда.
vec3 floorLighting(float x, float z, float screenX, FrogPose pose)
{
    const float units = 200.0/WIDTH;
    float dzPixel = z*z/(FOCAL*CAMERA_Y*iResolution.y);
    float pPixel = units*max(z/(FOCAL*iResolution.y),
                            dzPixel*length(vec2(screenX/FOCAL,1.0)));
    float castShadow = 0.0, contact = 0.0;
    const float halo = 0.09;
    const float silhouetteBottom = -0.025;
    const float silhouetteTop = HEIGHT+0.025;
    int first = max(0,int(ceil((z-FIRST_Z-silhouetteTop*SHADOW_SLOPE.y-halo)/ROW_STEP)));
    int last = min(ROWS-1,int(floor((z-FIRST_Z-silhouetteBottom*SHADOW_SLOPE.y+halo)/ROW_STEP)));
    for (int row=first; row<=last; ++row) {
        float dz = z-rowDepth(row);
        float height = dz/SHADOW_SLOPE.y;
        if (abs(dz)<halo) {
            vec2 under = vec2(contactDistanceX(x,row)/0.72,dz/0.082);
            contact = max(contact,exp(-1.8*dot(under,under)));
        }
        // Обратная проекция. Сначала идём к источнику света, затем выбираем
        // ячейку персонажа: даже точка пустого прохода может попасть в тень.
        int column;
        float localX;
        if (!repeatRow(x-height*SHADOW_SLOPE.x,row,column,localX)) continue;
        vec2 p = vec2(100.0+units*localX,93.0-units*height);
        float penumbra = 0.45 + 5.5*clamp(height/HEIGHT,0.0,1.0);
        float edge = min(11.0,sqrt(penumbra*penumbra+0.24*pPixel*pPixel));
        vec2 pad = edge*vec2(length(vec2(1.0,SHADOW_SLOPE.x/SHADOW_SLOPE.y)),1.0/SHADOW_SLOPE.y);
        if (p.x < -pad.x || p.x > 200.0+pad.x || p.y < -pad.y || p.y > 94.0+pad.y) continue;
        castShadow = max(castShadow, softSilhouette(p, pose, edge));
    }
    return mix(vec3(1.0),UMBRA,castShadow) * (1.0-0.19*contact);
}

vec3 floorColor(vec2 screen, FrogPose pose)
{
    float down = HORIZON-screen.y;
    if (down<=0.002) return MIST;
    float z = FOCAL*CAMERA_Y/down;
    float x = screen.x*z/FOCAL;
    vec3 ground = mix(vec3(0.268,0.362,0.768),vec3(0.297,0.401,0.814),
                      0.5+0.5*sin(0.42*x+0.21*z));
    ground *= floorLighting(x, z, screen.x, pose);
    return mix(ground,MIST,haze(z));
}

vec4 frogAt(vec2 p, vec3 fabric, FrogPose pose)
{
    vec4 art = vec4(0.0);
    drawSuit(art, p, pose.collarDrop, fabric);
    if (p.y < 76.0) {
        drawHead(art, p, pose.fromFrame, pose.toFrame, pose.headBlend);
        drawEyes(art, p, pose.fromFrame, pose.toFrame, pose.headBlend);
        drawMouth(art, p, pose.fromFrame, pose.toFrame, pose.mouthBlend);
    }
    float grain = paperGrain(floor(p))-0.5;
    art.rgb += grain*0.034*(1.0-smoothstep(0.6,2.0,spritePixel))*art.a;
    return art;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec2 screen = (fragCoord-0.5*iResolution.xy)/iResolution.y;
    float down = max(HORIZON-screen.y,0.0001);
    FrogPose pose = animatedPose(iTime);

    // Пересечение луча с вертикальным диапазоном фигур даёт только видимые ряды.
    const float margin = 0.045;
    float zNear = FOCAL*(CAMERA_Y-HEIGHT-margin)/down;
    float zFar  = FOCAL*(CAMERA_Y+margin)/down;
    int firstRow = int(clamp(ceil((zNear-FIRST_Z)/ROW_STEP),0.0,float(ROWS)));
    vec4 layers = vec4(0.0);  // RGB с предумноженной альфой
    const float opaque = 0.9995;
    for (int row=firstRow; row<ROWS && layers.a<=opaque; ++row) {
        float z = rowDepth(row);
        if (z>zFar) break;
        float s = FOCAL/z;
        int col;
        float localX;
        if (!repeatRow(screen.x/s,row,col,localX)) continue;
        vec2 cell = vec2(localX, CAMERA_Y-down/s);
        // У каждой лягушки одни контуры в системе 200 × 93, независимо от глубины.
        vec2 p = vec2(100.0+cell.x*200.0/WIDTH,93.0-cell.y*93.0/HEIGHT);
        if (p.x< -1.0 || p.x>201.0 || p.y< -1.0 || p.y>95.0) continue;
        spritePixel = 200.0/(WIDTH*s*iResolution.y);
        vec4 frog = frogAt(p, FABRICS[jacketIndex(col,row)], pose);
        float opacity = (1.0-layers.a)*frog.a;
        layers.rgb += opacity*mix(frog.rgb,MIST,haze(z));
        layers.a += opacity;
    }
    float floorWeight = (1.0-layers.a) * (1.0-step(opaque,layers.a));
    vec3 color = layers.rgb + floorWeight*floorColor(screen,pose);
    fragColor = vec4(color,1.0);
}

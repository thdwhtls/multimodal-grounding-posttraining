# refcoco_unc_testB: baseline_full_expr vs union_adaptive_rerank

## Summary

Case counts: helped=30, hurt=30

Tag counts: left/right/top/bottom=38, same-class disambiguation=30, reranker misselection=29, subject-object confusion=18, color/attribute=12, long relation expression=7, proposal miss=1, size/large-object=1

## Cases

### HELPED `562162_1057622_0`

![562162_1057622_0](000_helped_base0.10_adapt0.54_562162_1057622_0.jpg)

- expression: `brocolii on the middle bottom`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.100` box `[43.1, 10.8, 616.6, 434.1]`
- adaptive IoU: `0.543` box `[197.1, 338.9, 355.8, 428.6]`
- head noun: `brocolii`
- candidate queries: `['brocolii on the middle bottom', 'brocolii']`
- candidate count by query: `{'brocolii': 4, 'brocolii on the middle bottom': 1}`

### HELPED `532419_590738_0`

![532419_590738_0](001_helped_base0.21_adapt0.54_532419_590738_0.jpg)

- expression: `left zebra`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.207` box `[64.7, 145.8, 463.7, 478.5]`
- adaptive IoU: `0.541` box `[63.7, 200.5, 246.9, 477.4]`
- head noun: `zebra`
- candidate queries: `['left zebra', 'zebra']`
- candidate count by query: `{'zebra': 2, 'left zebra': 1}`

### HELPED `525342_1051532_2`

![525342_1051532_2](002_helped_base0.05_adapt0.99_525342_1051532_2.jpg)

- expression: `orange on the right`
- tags: left/right/top/bottom, color/attribute, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.048` box `[223.0, 161.0, 471.1, 415.6]`
- adaptive IoU: `0.993` box `[448.3, 140.0, 639.0, 377.7]`
- head noun: `orange`
- candidate queries: `['orange on the right', 'orange']`
- candidate count by query: `{'orange': 5}`

### HELPED `571694_298954_0`

![571694_298954_0](003_helped_base0.00_adapt0.96_571694_298954_0.jpg)

- expression: `L tie`
- tags: same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.000` box `[133.3, 110.5, 345.1, 432.2]`
- adaptive IoU: `0.958` box `[9.5, 66.3, 107.9, 377.5]`
- head noun: `tie`
- candidate queries: `['L tie', 'tie']`
- candidate count by query: `{'L tie': 4, 'tie': 1}`

### HELPED `537553_588061_2`

![537553_588061_2](004_helped_base0.00_adapt0.83_537553_588061_2.jpg)

- expression: `Bear on the left`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[352.3, 109.8, 538.7, 340.6]`
- adaptive IoU: `0.833` box `[131.5, 117.5, 312.7, 352.4]`
- head noun: `bear`
- candidate queries: `['Bear on the left', 'bear']`
- candidate count by query: `{'bear': 2}`

### HELPED `537188_1186316_1`

![537188_1186316_1](005_helped_base0.00_adapt0.97_537188_1186316_1.jpg)

- expression: `brown top case`
- tags: left/right/top/bottom, color/attribute, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.004` box `[308.4, 240.9, 638.8, 478.8]`
- adaptive IoU: `0.969` box `[0.6, 0.1, 441.1, 241.0]`
- head noun: `brown`
- candidate queries: `['brown top case', 'brown']`
- candidate count by query: `{'brown': 3, 'brown top case': 2}`

### HELPED `537127_117394_1`

![537127_117394_1](006_helped_base0.00_adapt0.95_537127_117394_1.jpg)

- expression: `rt bottom chair`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[0.7, 81.7, 215.8, 265.9]`
- adaptive IoU: `0.947` box `[336.0, 157.7, 499.0, 333.0]`
- head noun: `chair`
- candidate queries: `['rt bottom chair', 'chair']`
- candidate count by query: `{'chair': 2, 'rt bottom chair': 1}`

### HELPED `535399_87534_1`

![535399_87534_1](007_helped_base0.00_adapt0.98_535399_87534_1.jpg)

- expression: `honey left bottom`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[318.5, 1.0, 622.1, 478.4]`
- adaptive IoU: `0.979` box `[0.4, 124.5, 296.3, 479.0]`
- head noun: `honey`
- candidate queries: `['honey left bottom', 'honey']`
- candidate count by query: `{'honey': 5}`

### HELPED `579299_680596_0`

![579299_680596_0](008_helped_base0.00_adapt0.94_579299_680596_0.jpg)

- expression: `top right ice glass`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[13.5, 78.5, 154.5, 301.2]`
- adaptive IoU: `0.936` box `[497.7, 31.0, 597.0, 192.3]`
- head noun: `glass`
- candidate queries: `['top right ice glass', 'glass']`
- candidate count by query: `{'glass': 2}`

### HELPED `530406_591041_1`

![530406_591041_1](009_helped_base0.06_adapt0.98_530406_591041_1.jpg)

- expression: `left zebra`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.055` box `[190.5, 86.2, 387.0, 528.2]`
- adaptive IoU: `0.978` box `[91.4, 179.1, 208.8, 520.8]`
- head noun: `zebra`
- candidate queries: `['left zebra', 'zebra']`
- candidate count by query: `{'zebra': 2}`

### HELPED `567396_2191497_0`

![567396_2191497_0](010_helped_base0.00_adapt0.90_567396_2191497_0.jpg)

- expression: `horse far left`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[188.2, 159.1, 271.2, 462.4]`
- adaptive IoU: `0.897` box `[25.1, 171.1, 120.5, 451.1]`
- head noun: `horse`
- candidate queries: `['horse far left', 'horse']`
- candidate count by query: `{'horse': 4, 'horse far left': 1}`

### HELPED `579057_1912382_0`

![579057_1912382_0](011_helped_base0.04_adapt0.86_579057_1912382_0.jpg)

- expression: `left orange`
- tags: left/right/top/bottom, color/attribute, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.038` box `[91.5, 291.4, 229.6, 431.7]`
- adaptive IoU: `0.857` box `[0.2, 380.3, 110.3, 518.8]`
- head noun: `orange`
- candidate queries: `['left orange', 'orange']`
- candidate count by query: `{'orange': 5}`

### HELPED `558576_1572646_1`

![558576_1572646_1](012_helped_base0.08_adapt0.85_558576_1572646_1.jpg)

- expression: `bagel on right`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.077` box `[241.9, 170.1, 449.8, 386.3]`
- adaptive IoU: `0.853` box `[403.3, 127.2, 557.1, 315.8]`
- head noun: `bagel`
- candidate queries: `['bagel on right', 'bagel']`
- candidate count by query: `{'bagel': 4, 'bagel on right': 1}`

### HELPED `526695_2080923_2`

![526695_2080923_2](013_helped_base0.01_adapt0.55_526695_2080923_2.jpg)

- expression: `black luggage? in the center on top of white box.`
- tags: left/right/top/bottom, color/attribute, long relation expression, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.008` box `[283.2, 428.9, 457.3, 616.6]`
- adaptive IoU: `0.550` box `[83.2, 294.7, 391.6, 499.5]`
- head noun: `black`
- candidate queries: `['black luggage? in the center on top of white box.', 'black']`
- candidate count by query: `{'black luggage? in the center on top of white box.': 3}`

### HELPED `559830_584976_2`

![559830_584976_2](014_helped_base0.08_adapt0.97_559830_584976_2.jpg)

- expression: `right elephant but`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.083` box `[1.8, 58.3, 589.1, 423.6]`
- adaptive IoU: `0.972` box `[536.7, 77.4, 639.0, 426.0]`
- head noun: `elephant`
- candidate queries: `['right elephant but', 'elephant']`
- candidate count by query: `{'elephant': 3}`

### HELPED `548875_584916_0`

![548875_584916_0](015_helped_base0.00_adapt0.97_548875_584916_0.jpg)

- expression: `elephant on right`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[67.5, 143.1, 241.6, 378.3]`
- adaptive IoU: `0.965` box `[397.1, 181.1, 596.9, 340.2]`
- head noun: `elephant`
- candidate queries: `['elephant on right', 'elephant']`
- candidate count by query: `{'elephant': 5}`

### HELPED `525342_1907837_2`

![525342_1907837_2](016_helped_base0.06_adapt0.95_525342_1907837_2.jpg)

- expression: `apple far left`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.056` box `[135.7, 97.7, 301.5, 270.0]`
- adaptive IoU: `0.953` box `[0.2, 75.2, 154.8, 247.0]`
- head noun: `apple`
- candidate queries: `['apple far left', 'apple']`
- candidate count by query: `{'apple': 5}`

### HELPED `579299_680596_1`

![579299_680596_1](017_helped_base0.00_adapt0.94_579299_680596_1.jpg)

- expression: `glass of ice, upper right corner`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[14.2, 78.7, 154.6, 301.3]`
- adaptive IoU: `0.936` box `[497.7, 31.0, 597.0, 192.3]`
- head noun: `glass`
- candidate queries: `['glass of ice, upper right corner', 'glass']`
- candidate count by query: `{'glass': 2, 'glass of ice, upper right corner': 1}`

### HELPED `578294_1155078_1`

![578294_1155078_1](018_helped_base0.00_adapt0.94_578294_1155078_1.jpg)

- expression: `red vase on left`
- tags: left/right/top/bottom, color/attribute, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[243.4, 96.0, 390.7, 421.2]`
- adaptive IoU: `0.936` box `[25.6, 171.3, 188.2, 422.4]`
- head noun: `red`
- candidate queries: `['red vase on left', 'red']`
- candidate count by query: `{'red vase on left': 3}`

### HELPED `537127_117394_0`

![537127_117394_0](019_helped_base0.00_adapt0.95_537127_117394_0.jpg)

- expression: `lower right chair`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[0.9, 81.2, 215.9, 266.1]`
- adaptive IoU: `0.947` box `[336.0, 157.7, 499.0, 333.0]`
- head noun: `chair`
- candidate queries: `['lower right chair', 'chair']`
- candidate count by query: `{'chair': 3}`

### HELPED `537188_1185957_0`

![537188_1185957_0](020_helped_base0.14_adapt0.98_537188_1185957_0.jpg)

- expression: `WHITE SUITCASE IN CENTER`
- tags: color/attribute, same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.141` box `[1.3, 136.1, 261.1, 477.9]`
- adaptive IoU: `0.978` box `[146.3, 15.4, 639.0, 477.9]`
- head noun: `suitcase`
- candidate queries: `['WHITE SUITCASE IN CENTER', 'suitcase', 'white suitcase']`
- candidate count by query: `{'suitcase': 4, 'white suitcase': 1}`

### HELPED `554010_365709_1`

![554010_365709_1](021_helped_base0.00_adapt0.97_554010_365709_1.jpg)

- expression: `far right red bus`
- tags: left/right/top/bottom, color/attribute, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[81.5, 54.6, 431.1, 332.9]`
- adaptive IoU: `0.969` box `[557.2, 148.3, 639.0, 281.3]`
- head noun: `bus`
- candidate queries: `['far right red bus', 'bus', 'red bus']`
- candidate count by query: `{'bus': 5}`

### HELPED `561545_1552919_1`

![561545_1552919_1](022_helped_base0.00_adapt0.92_561545_1552919_1.jpg)

- expression: `half a sub on right`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[18.1, 230.5, 268.5, 424.4]`
- adaptive IoU: `0.924` box `[484.2, 255.7, 639.0, 425.5]`
- head noun: `half`
- candidate queries: `['half a sub on right', 'half']`
- candidate count by query: `{'half': 3, 'half a sub on right': 2}`

### HELPED `578002_87697_0`

![578002_87697_0](023_helped_base0.06_adapt0.95_578002_87697_0.jpg)

- expression: `left most bottle`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.056` box `[120.7, 69.6, 260.6, 381.0]`
- adaptive IoU: `0.947` box `[14.2, 184.2, 137.2, 444.0]`
- head noun: `bottle`
- candidate queries: `['left most bottle', 'bottle']`
- candidate count by query: `{'bottle': 5}`

### HELPED `558576_1925889_1`

![558576_1925889_1](024_helped_base0.00_adapt0.91_558576_1925889_1.jpg)

- expression: `top doughnut`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[242.0, 170.1, 449.6, 385.9]`
- adaptive IoU: `0.910` box `[214.2, 38.7, 379.7, 160.6]`
- head noun: `doughnut`
- candidate queries: `['top doughnut', 'doughnut']`
- candidate count by query: `{'doughnut': 5}`

### HELPED `536960_79359_1`

![536960_79359_1](025_helped_base0.00_adapt0.82_536960_79359_1.jpg)

- expression: `left bottle`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[192.2, 25.2, 340.8, 629.7]`
- adaptive IoU: `0.821` box `[42.4, 36.2, 178.5, 588.6]`
- head noun: `bottle`
- candidate queries: `['left bottle', 'bottle']`
- candidate count by query: `{'left bottle': 2}`

### HELPED `571694_1442290_1`

![571694_1442290_1](026_helped_base0.00_adapt0.91_571694_1442290_1.jpg)

- expression: `far right tie`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[133.1, 110.5, 344.2, 432.3]`
- adaptive IoU: `0.912` box `[499.7, 67.9, 599.0, 319.0]`
- head noun: `tie`
- candidate queries: `['far right tie', 'tie']`
- candidate count by query: `{'tie': 3, 'far right tie': 1}`

### HELPED `563658_1368956_0`

![563658_1368956_0](027_helped_base0.02_adapt0.90_563658_1368956_0.jpg)

- expression: `truck left`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.023` box `[279.8, 241.1, 638.7, 477.6]`
- adaptive IoU: `0.903` box `[0.3, 243.0, 300.4, 402.8]`
- head noun: `truck`
- candidate queries: `['truck left', 'truck']`
- candidate count by query: `{'truck': 2}`

### HELPED `567616_1052668_2`

![567616_1052668_2](028_helped_base0.19_adapt0.96_567616_1052668_2.jpg)

- expression: `bottom slice`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.192` box `[157.6, 66.4, 568.3, 481.4]`
- adaptive IoU: `0.964` box `[345.6, 224.7, 519.3, 413.2]`
- head noun: `slice`
- candidate queries: `['bottom slice', 'slice']`
- candidate count by query: `{'slice': 2, 'bottom slice': 1}`

### HELPED `578294_1155078_2`

![578294_1155078_2](029_helped_base0.00_adapt0.95_578294_1155078_2.jpg)

- expression: `left vase`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[244.4, 97.6, 390.6, 420.6]`
- adaptive IoU: `0.952` box `[26.9, 173.6, 187.5, 421.4]`
- head noun: `vase`
- candidate queries: `['left vase', 'vase']`
- candidate count by query: `{'vase': 3, 'left vase': 1}`

### HURT `525459_1079321_1`

![525459_1079321_1](030_hurt_base0.97_adapt0.05_525459_1079321_1.jpg)

- expression: `doughnut closest to us on left`
- tags: left/right/top/bottom, long relation expression, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.972` box `[0.7, 184.0, 194.2, 352.9]`
- adaptive IoU: `0.050` box `[0.4, 69.2, 151.6, 200.1]`
- head noun: `doughnut`
- candidate queries: `['doughnut closest to us on left', 'doughnut']`
- candidate count by query: `{'doughnut': 5}`

### HURT `566992_331333_2`

![566992_331333_2](031_hurt_base0.95_adapt0.19_566992_331333_2.jpg)

- expression: `rt fridge`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.952` box `[232.2, 121.7, 335.6, 337.0]`
- adaptive IoU: `0.186` box `[164.4, 167.0, 272.4, 355.8]`
- head noun: `fridge`
- candidate queries: `['rt fridge', 'fridge']`
- candidate count by query: `{'rt fridge': 1, 'fridge': 2}`

### HURT `546408_281095_1`

![546408_281095_1](032_hurt_base0.81_adapt0.05_546408_281095_1.jpg)

- expression: `UMBRELLA`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.813` box `[174.0, 33.6, 583.4, 388.2]`
- adaptive IoU: `0.047` box `[0.4, 124.8, 218.0, 424.0]`
- head noun: `umbrella`
- candidate queries: `['UMBRELLA', 'umbrella']`
- candidate count by query: `{'UMBRELLA': 2}`

### HURT `578002_87597_1`

![578002_87597_1](033_hurt_base0.92_adapt0.03_578002_87597_1.jpg)

- expression: `bottle with white label`
- tags: color/attribute, subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.918` box `[120.6, 68.9, 261.0, 381.5]`
- adaptive IoU: `0.033` box `[14.2, 184.2, 137.2, 444.0]`
- head noun: `bottle`
- candidate queries: `['bottle with white label', 'bottle']`
- candidate count by query: `{'bottle': 5}`

### HURT `572487_407458_2`

![572487_407458_2](034_hurt_base0.91_adapt0.00_572487_407458_2.jpg)

- expression: `stoplight that is green`
- tags: color/attribute, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.914` box `[213.9, 177.6, 325.0, 429.7]`
- adaptive IoU: `0.000` box `[206.3, 493.6, 248.2, 578.9]`
- head noun: `stoplight`
- candidate queries: `['stoplight that is green', 'stoplight']`
- candidate count by query: `{'stoplight': 5}`

### HURT `537188_1185957_2`

![537188_1185957_2](035_hurt_base0.74_adapt0.33_537188_1185957_2.jpg)

- expression: `the cream colored luggage with brown piping`
- tags: color/attribute, long relation expression, subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.740` box `[2.6, 4.2, 637.0, 477.2]`
- adaptive IoU: `0.334` box `[308.0, 241.7, 638.3, 478.5]`
- head noun: `cream`
- candidate queries: `['the cream colored luggage with brown piping', 'cream']`
- candidate count by query: `{'the cream colored luggage with brown piping': 3}`

### HURT `579057_1549021_1`

![579057_1549021_1](036_hurt_base0.72_adapt0.14_579057_1549021_1.jpg)

- expression: `the apple at the bottom`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.717` box `[79.6, 427.8, 283.8, 636.8]`
- adaptive IoU: `0.137` box `[48.2, 511.8, 158.8, 639.0]`
- head noun: `apple`
- candidate queries: `['the apple at the bottom', 'apple']`
- candidate count by query: `{'apple': 3, 'the apple at the bottom': 1}`

### HURT `567937_580960_1`

![567937_580960_1](037_hurt_base0.99_adapt0.26_567937_580960_1.jpg)

- expression: `standing`
- tags: subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.993` box `[105.4, 17.2, 555.0, 411.2]`
- adaptive IoU: `0.265` box `[196.1, 274.3, 558.8, 434.2]`
- head noun: `standing`
- candidate queries: `['standing']`
- candidate count by query: `{'standing': 2}`

### HURT `559830_582271_1`

![559830_582271_1](038_hurt_base0.98_adapt0.17_559830_582271_1.jpg)

- expression: `center elephant`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.978` box `[0.5, 59.1, 588.7, 425.6]`
- adaptive IoU: `0.171` box `[478.9, 77.0, 639.0, 425.7]`
- head noun: `elephant`
- candidate queries: `['center elephant', 'elephant']`
- candidate count by query: `{'center elephant': 2, 'elephant': 1}`

### HURT `578002_87597_2`

![578002_87597_2](039_hurt_base0.92_adapt0.03_578002_87597_2.jpg)

- expression: `2nd wine bottle from the left`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.917` box `[120.0, 68.8, 261.3, 382.0]`
- adaptive IoU: `0.033` box `[14.2, 184.2, 137.2, 444.0]`
- head noun: `bottle`
- candidate queries: `['2nd wine bottle from the left', 'bottle']`
- candidate count by query: `{'bottle': 5}`

### HURT `525342_1047856_1`

![525342_1047856_1](040_hurt_base0.96_adapt0.05_525342_1047856_1.jpg)

- expression: `red apple in between two green apples`
- tags: color/attribute, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.965` box `[135.8, 98.5, 301.6, 269.4]`
- adaptive IoU: `0.048` box `[0.2, 75.2, 154.8, 247.0]`
- head noun: `apple`
- candidate queries: `['red apple in between two green apples', 'apple', 'red apple']`
- candidate count by query: `{'apple': 5}`

### HURT `561545_312688_1`

![561545_312688_1](041_hurt_base0.95_adapt0.21_561545_312688_1.jpg)

- expression: `middle hotdog most towards us`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.952` box `[258.2, 227.1, 484.9, 424.4]`
- adaptive IoU: `0.213` box `[16.8, 83.8, 637.0, 425.6]`
- head noun: `middle`
- candidate queries: `['middle hotdog most towards us', 'middle']`
- candidate count by query: `{'middle': 2, 'middle hotdog most towards us': 3}`

### HURT `555020_1041776_0`

![555020_1041776_0](042_hurt_base0.94_adapt0.35_555020_1041776_0.jpg)

- expression: `the banana on the spoon`
- tags: subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.942` box `[196.5, 143.4, 434.4, 351.6]`
- adaptive IoU: `0.354` box `[140.1, 84.1, 637.7, 382.8]`
- head noun: `banana`
- candidate queries: `['the banana on the spoon', 'banana']`
- candidate count by query: `{'the banana on the spoon': 2, 'banana': 2}`

### HURT `581346_588533_0`

![581346_588533_0](043_hurt_base0.78_adapt0.04_581346_588533_0.jpg)

- expression: `zebra right butt`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.784` box `[128.0, 47.8, 268.5, 242.3]`
- adaptive IoU: `0.041` box `[263.5, 70.4, 279.0, 196.5]`
- head noun: `zebra`
- candidate queries: `['zebra right butt', 'zebra']`
- candidate count by query: `{'zebra': 3}`

### HURT `552549_675273_2`

![552549_675273_2](044_hurt_base0.93_adapt0.19_552549_675273_2.jpg)

- expression: `the glass on left next to plate`
- tags: left/right/top/bottom, long relation expression, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.933` box `[15.7, 205.0, 156.3, 415.3]`
- adaptive IoU: `0.189` box `[0.2, 158.9, 67.0, 338.2]`
- head noun: `glass`
- candidate queries: `['the glass on left next to plate', 'glass']`
- candidate count by query: `{'glass': 3, 'the glass on left next to plate': 2}`

### HURT `578002_666957_2`

![578002_666957_2](045_hurt_base0.57_adapt0.00_578002_666957_2.jpg)

- expression: `afto`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.566` box `[260.9, 79.5, 509.5, 618.5]`
- adaptive IoU: `0.000` box `[121.1, 70.0, 260.3, 380.3]`
- head noun: `afto`
- candidate queries: `['afto']`
- candidate count by query: `{'afto': 4}`

### HURT `562162_1056049_1`

![562162_1056049_1](046_hurt_base0.93_adapt0.16_562162_1056049_1.jpg)

- expression: `broccoli right!`
- tags: left/right/top/bottom, proposal miss
- route: `adaptive:spatial_only`
- baseline IoU: `0.934` box `[292.7, 11.0, 617.5, 385.3]`
- adaptive IoU: `0.156` box `[465.9, 250.2, 617.9, 376.0]`
- head noun: `broccoli`
- candidate queries: `['broccoli right!', 'broccoli']`
- candidate count by query: `{'broccoli': 5}`

### HURT `575519_249393_0`

![575519_249393_0](047_hurt_base0.92_adapt0.35_575519_249393_0.jpg)

- expression: `The boat in the foreground, close to teh camera. Don't click the guy in the boat.`
- tags: long relation expression, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.919` box `[232.2, 252.6, 637.8, 422.9]`
- adaptive IoU: `0.352` box `[320.4, 2.0, 595.4, 421.8]`
- head noun: `boat`
- candidate queries: `["The boat in the foreground, close to teh camera. Don't click the guy in the boat.", 'boat']`
- candidate count by query: `{"The boat in the foreground, close to teh camera. Don't click the guy in the boat.": 2, 'boat': 3}`

### HURT `554703_1979727_1`

![554703_1979727_1](048_hurt_base0.93_adapt0.32_554703_1979727_1.jpg)

- expression: `oven door not covered by towels`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.928` box `[1.5, 309.7, 564.6, 477.7]`
- adaptive IoU: `0.321` box `[0.6, 0.2, 571.8, 479.0]`
- head noun: `oven`
- candidate queries: `['oven door not covered by towels', 'oven']`
- candidate count by query: `{'oven': 1, 'oven door not covered by towels': 2}`

### HURT `536960_79247_1`

![536960_79247_1](049_hurt_base0.92_adapt0.00_536960_79247_1.jpg)

- expression: `Wine in middle`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.918` box `[191.6, 25.1, 341.2, 629.8]`
- adaptive IoU: `0.000` box `[42.4, 37.2, 178.6, 588.7]`
- head noun: `wine`
- candidate queries: `['Wine in middle', 'wine']`
- candidate count by query: `{'wine': 2}`

### HURT `525459_1079321_0`

![525459_1079321_0](050_hurt_base0.98_adapt0.05_525459_1079321_0.jpg)

- expression: `left donut next to choclate sign`
- tags: left/right/top/bottom, long relation expression, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.977` box `[0.7, 184.2, 194.6, 353.6]`
- adaptive IoU: `0.054` box `[0.3, 74.6, 152.2, 200.8]`
- head noun: `donut`
- candidate queries: `['left donut next to choclate sign', 'donut']`
- candidate count by query: `{'donut': 4}`

### HURT `536823_1673876_0`

![536823_1673876_0](051_hurt_base0.97_adapt0.23_536823_1673876_0.jpg)

- expression: `the brown teddy bear`
- tags: color/attribute, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.968` box `[1.2, 1.2, 250.8, 424.2]`
- adaptive IoU: `0.227` box `[131.7, 21.4, 490.8, 425.0]`
- head noun: `bear`
- candidate queries: `['the brown teddy bear', 'bear']`
- candidate count by query: `{'the brown teddy bear': 3}`

### HURT `575519_249393_1`

![575519_249393_1](052_hurt_base0.90_adapt0.13_575519_249393_1.jpg)

- expression: `Boat closest in pic`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.902` box `[232.0, 255.7, 638.1, 422.7]`
- adaptive IoU: `0.126` box `[200.8, 195.4, 404.9, 303.5]`
- head noun: `boat`
- candidate queries: `['Boat closest in pic', 'boat']`
- candidate count by query: `{'boat': 3}`

### HURT `579057_1048673_1`

![579057_1048673_1](053_hurt_base0.96_adapt0.01_579057_1048673_1.jpg)

- expression: `pear on right`
- tags: left/right/top/bottom, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.962` box `[226.5, 287.4, 421.6, 496.2]`
- adaptive IoU: `0.008` box `[270.1, 494.8, 409.1, 639.0]`
- head noun: `pear`
- candidate queries: `['pear on right', 'pear']`
- candidate count by query: `{'pear': 5}`

### HURT `581346_588533_1`

![581346_588533_1](054_hurt_base0.79_adapt0.04_581346_588533_1.jpg)

- expression: `zebra on right`
- tags: left/right/top/bottom, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.785` box `[127.7, 47.8, 268.2, 242.0]`
- adaptive IoU: `0.041` box `[263.5, 70.4, 279.0, 196.5]`
- head noun: `zebra`
- candidate queries: `['zebra on right', 'zebra']`
- candidate count by query: `{'zebra': 3, 'zebra on right': 1}`

### HURT `568341_1075918_1`

![568341_1075918_1](055_hurt_base0.92_adapt0.17_568341_1075918_1.jpg)

- expression: `while pizza`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.925` box `[13.6, 388.1, 426.0, 595.9]`
- adaptive IoU: `0.169` box `[52.9, 138.9, 332.0, 470.0]`
- head noun: `pizza`
- candidate queries: `['while pizza', 'pizza']`
- candidate count by query: `{'pizza': 2, 'while pizza': 1}`

### HURT `567937_580960_2`

![567937_580960_2](056_hurt_base0.99_adapt0.25_567937_580960_2.jpg)

- expression: `the big elephant`
- tags: size/large-object, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.993` box `[105.0, 17.1, 555.4, 410.5]`
- adaptive IoU: `0.253` box `[211.2, 274.8, 558.3, 433.9]`
- head noun: `elephant`
- candidate queries: `['the big elephant', 'elephant']`
- candidate count by query: `{'elephant': 2}`

### HURT `546408_281095_0`

![546408_281095_0](057_hurt_base0.81_adapt0.05_546408_281095_0.jpg)

- expression: `umbrella`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.813` box `[174.0, 33.6, 583.4, 388.2]`
- adaptive IoU: `0.047` box `[0.4, 124.8, 218.0, 424.0]`
- head noun: `umbrella`
- candidate queries: `['umbrella']`
- candidate count by query: `{'umbrella': 2}`

### HURT `545411_1904106_1`

![545411_1904106_1](058_hurt_base0.95_adapt0.00_545411_1904106_1.jpg)

- expression: `righth one`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.950` box `[467.9, 29.4, 615.7, 294.1]`
- adaptive IoU: `0.000` box `[159.0, 27.0, 300.4, 294.9]`
- head noun: `righth`
- candidate queries: `['righth one', 'righth']`
- candidate count by query: `{'righth one': 4}`

### HURT `579057_1050727_0`

![579057_1050727_0](059_hurt_base0.92_adapt0.08_579057_1050727_0.jpg)

- expression: `center lemon that is on top of the aaple`
- tags: left/right/top/bottom, long relation expression, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.919` box `[91.1, 290.2, 230.0, 430.7]`
- adaptive IoU: `0.079` box `[1.8, 13.9, 423.6, 638.1]`
- head noun: `center`
- candidate queries: `['center lemon that is on top of the aaple', 'center']`
- candidate count by query: `{'center': 1, 'center lemon that is on top of the aaple': 4}`

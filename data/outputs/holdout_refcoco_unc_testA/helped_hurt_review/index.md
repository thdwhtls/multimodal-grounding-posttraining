# refcoco_unc_testA: baseline_full_expr vs union_adaptive_rerank

## Summary

Case counts: helped=30, hurt=30

Tag counts: left/right/top/bottom=35, same-class disambiguation=30, reranker misselection=29, subject-object confusion=22, color/attribute=17, long relation expression=7, proposal miss=1

## Cases

### HELPED `573704_438108_0`

![573704_438108_0](000_helped_base0.22_adapt0.94_573704_438108_0.jpg)

- expression: `middle guy`
- tags: same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.221` box `[364.1, 102.7, 617.0, 477.0]`
- adaptive IoU: `0.943` box `[258.7, 136.6, 443.7, 497.1]`
- head noun: `middle`
- candidate queries: `['middle guy', 'middle']`
- candidate count by query: `{'middle guy': 3, 'middle': 2}`

### HELPED `531778_2150525_1`

![531778_2150525_1](001_helped_base0.00_adapt0.87_531778_2150525_1.jpg)

- expression: `man on far right`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[210.2, 197.4, 279.2, 404.0]`
- adaptive IoU: `0.866` box `[553.3, 160.6, 639.0, 479.0]`
- head noun: `man`
- candidate queries: `['man on far right', 'man']`
- candidate count by query: `{'man': 5}`

### HELPED `524155_544355_1`

![524155_544355_1](002_helped_base0.16_adapt0.97_524155_544355_1.jpg)

- expression: `guy in gray shirt on left`
- tags: left/right/top/bottom, color/attribute, long relation expression, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.155` box `[152.8, 1.1, 324.9, 230.2]`
- adaptive IoU: `0.974` box `[0.6, 0.3, 202.4, 231.0]`
- head noun: `guy`
- candidate queries: `['guy in gray shirt on left', 'guy']`
- candidate count by query: `{'guy': 2, 'guy in gray shirt on left': 1}`

### HELPED `538518_235828_0`

![538518_235828_0](003_helped_base0.00_adapt0.92_538518_235828_0.jpg)

- expression: `guy closest black shirt`
- tags: color/attribute, same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.000` box `[187.3, 145.2, 321.3, 478.0]`
- adaptive IoU: `0.918` box `[412.5, 104.3, 566.1, 478.4]`
- head noun: `guy`
- candidate queries: `['guy closest black shirt', 'guy']`
- candidate count by query: `{'guy': 4, 'guy closest black shirt': 1}`

### HELPED `536055_521166_2`

![536055_521166_2](004_helped_base0.09_adapt0.93_536055_521166_2.jpg)

- expression: `guy on right top`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.086` box `[13.9, 57.6, 473.7, 636.7]`
- adaptive IoU: `0.928` box `[397.6, 24.4, 479.0, 369.4]`
- head noun: `guy`
- candidate queries: `['guy on right top', 'guy']`
- candidate count by query: `{'guy': 5}`

### HELPED `535218_528482_2`

![535218_528482_2](005_helped_base0.19_adapt0.97_535218_528482_2.jpg)

- expression: `left guy`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.191` box `[168.7, 4.5, 325.0, 493.8]`
- adaptive IoU: `0.966` box `[100.0, 99.2, 225.6, 434.5]`
- head noun: `guy`
- candidate queries: `['left guy', 'guy']`
- candidate count by query: `{'guy': 2}`

### HELPED `532622_455151_0`

![532622_455151_0](006_helped_base0.00_adapt0.94_532622_455151_0.jpg)

- expression: `person right`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[61.4, 312.2, 156.9, 633.0]`
- adaptive IoU: `0.938` box `[171.9, 329.5, 269.4, 584.3]`
- head noun: `person`
- candidate queries: `['person right', 'person']`
- candidate count by query: `{'person': 2}`

### HELPED `531778_2150525_0`

![531778_2150525_0](007_helped_base0.00_adapt0.86_531778_2150525_0.jpg)

- expression: `guy on far right`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[210.0, 197.1, 279.3, 404.2]`
- adaptive IoU: `0.864` box `[553.1, 160.5, 639.0, 478.8]`
- head noun: `guy`
- candidate queries: `['guy on far right', 'guy']`
- candidate count by query: `{'guy': 5}`

### HELPED `576286_494453_0`

![576286_494453_0](008_helped_base0.06_adapt0.87_576286_494453_0.jpg)

- expression: `guy on left of screen red shirt`
- tags: left/right/top/bottom, color/attribute, long relation expression, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.064` box `[33.5, 50.8, 295.4, 622.6]`
- adaptive IoU: `0.870` box `[0.6, 145.5, 71.8, 486.1]`
- head noun: `guy`
- candidate queries: `['guy on left of screen red shirt', 'guy']`
- candidate count by query: `{'guy': 3, 'guy on left of screen red shirt': 2}`

### HELPED `561454_524863_2`

![561454_524863_2](009_helped_base0.00_adapt0.96_561454_524863_2.jpg)

- expression: `fatty boom boom`
- tags: same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.000` box `[89.9, 16.1, 219.4, 212.7]`
- adaptive IoU: `0.964` box `[284.5, 61.0, 563.2, 467.3]`
- head noun: `fatty`
- candidate queries: `['fatty boom boom', 'fatty']`
- candidate count by query: `{'fatty': 3, 'fatty boom boom': 1}`

### HELPED `530903_482816_0`

![530903_482816_0](010_helped_base0.00_adapt0.95_530903_482816_0.jpg)

- expression: `man on left`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[316.6, 114.5, 498.6, 409.6]`
- adaptive IoU: `0.954` box `[53.2, 102.4, 233.5, 398.2]`
- head noun: `man`
- candidate queries: `['man on left', 'man']`
- candidate count by query: `{'man': 3}`

### HELPED `569255_478098_1`

![569255_478098_1](011_helped_base0.00_adapt0.97_569255_478098_1.jpg)

- expression: `woman right`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[324.5, 122.3, 456.0, 281.2]`
- adaptive IoU: `0.966` box `[488.8, 149.8, 607.8, 337.7]`
- head noun: `woman`
- candidate queries: `['woman right', 'woman']`
- candidate count by query: `{'woman': 5}`

### HELPED `551172_567534_2`

![551172_567534_2](012_helped_base0.02_adapt0.96_551172_567534_2.jpg)

- expression: `top guy`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.015` box `[181.2, 207.4, 397.4, 341.5]`
- adaptive IoU: `0.957` box `[201.2, 66.2, 352.2, 211.6]`
- head noun: `guy`
- candidate queries: `['top guy', 'guy']`
- candidate count by query: `{'top guy': 1, 'guy': 2}`

### HELPED `524155_544355_2`

![524155_544355_2](013_helped_base0.16_adapt0.97_524155_544355_2.jpg)

- expression: `left person`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.158` box `[152.1, 0.7, 324.2, 230.9]`
- adaptive IoU: `0.972` box `[0.3, 0.2, 202.5, 231.0]`
- head noun: `person`
- candidate queries: `['left person', 'person']`
- candidate count by query: `{'person': 4}`

### HELPED `580668_428963_0`

![580668_428963_0](014_helped_base0.00_adapt0.95_580668_428963_0.jpg)

- expression: `person on left of bench`
- tags: left/right/top/bottom, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[384.9, 205.1, 512.8, 414.4]`
- adaptive IoU: `0.946` box `[125.5, 206.2, 260.6, 396.7]`
- head noun: `person`
- candidate queries: `['person on left of bench', 'person']`
- candidate count by query: `{'person': 2, 'person on left of bench': 1}`

### HELPED `576286_494453_2`

![576286_494453_2](015_helped_base0.06_adapt0.87_576286_494453_2.jpg)

- expression: `guy in red on left`
- tags: left/right/top/bottom, color/attribute, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.064` box `[33.3, 50.9, 295.6, 622.8]`
- adaptive IoU: `0.870` box `[0.6, 145.5, 71.8, 486.1]`
- head noun: `guy`
- candidate queries: `['guy in red on left', 'guy']`
- candidate count by query: `{'guy': 3}`

### HELPED `534711_1210853_1`

![534711_1210853_1](016_helped_base0.21_adapt0.91_534711_1210853_1.jpg)

- expression: `person in hat and black coat in middle on left side edge`
- tags: left/right/top/bottom, color/attribute, long relation expression, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.211` box `[33.0, 99.5, 119.4, 327.8]`
- adaptive IoU: `0.909` box `[0.1, 228.2, 110.1, 455.6]`
- head noun: `person`
- candidate queries: `['person in hat and black coat in middle on left side edge', 'person']`
- candidate count by query: `{'person': 5}`

### HELPED `536055_467295_1`

![536055_467295_1](017_helped_base0.18_adapt0.92_536055_467295_1.jpg)

- expression: `person on left - half out of picture - black shirt`
- tags: left/right/top/bottom, color/attribute, long relation expression, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.177` box `[19.5, 57.9, 474.3, 637.6]`
- adaptive IoU: `0.917` box `[0.4, 40.1, 124.5, 559.3]`
- head noun: `person`
- candidate queries: `['person on left - half out of picture - black shirt', 'person']`
- candidate count by query: `{'person': 5}`

### HELPED `558444_1327787_1`

![558444_1327787_1](018_helped_base0.00_adapt1.00_558444_1327787_1.jpg)

- expression: `girl, lower-left corner`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[286.7, 58.1, 418.9, 346.7]`
- adaptive IoU: `0.999` box `[3.5, 88.4, 212.6, 348.0]`
- head noun: `girl`
- candidate queries: `['girl, lower-left corner', 'girl']`
- candidate count by query: `{'girl': 5}`

### HELPED `571563_554608_0`

![571563_554608_0](019_helped_base0.00_adapt0.95_571563_554608_0.jpg)

- expression: `left guy`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[387.0, 57.1, 509.6, 342.0]`
- adaptive IoU: `0.952` box `[144.6, 54.7, 273.0, 358.8]`
- head noun: `guy`
- candidate queries: `['left guy', 'guy']`
- candidate count by query: `{'guy': 3}`

### HELPED `573704_516151_0`

![573704_516151_0](020_helped_base0.00_adapt0.84_573704_516151_0.jpg)

- expression: `left man`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[365.3, 103.1, 616.8, 476.8]`
- adaptive IoU: `0.838` box `[87.9, 138.6, 277.1, 497.6]`
- head noun: `man`
- candidate queries: `['left man', 'man']`
- candidate count by query: `{'man': 3}`

### HELPED `563364_1325633_0`

![563364_1325633_0](021_helped_base0.00_adapt0.94_563364_1325633_0.jpg)

- expression: `far right woman`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[408.0, 25.5, 490.3, 251.6]`
- adaptive IoU: `0.940` box `[502.2, 20.7, 585.6, 248.3]`
- head noun: `woman`
- candidate queries: `['far right woman', 'woman']`
- candidate count by query: `{'woman': 5}`

### HELPED `534559_188340_2`

![534559_188340_2](022_helped_base0.06_adapt0.93_534559_188340_2.jpg)

- expression: `dude right`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.058` box `[137.1, 217.9, 309.9, 638.3]`
- adaptive IoU: `0.934` box `[285.8, 213.2, 424.0, 638.7]`
- head noun: `dude`
- candidate queries: `['dude right', 'dude']`
- candidate count by query: `{'dude': 2, 'dude right': 1}`

### HELPED `576286_494453_1`

![576286_494453_1](023_helped_base0.06_adapt0.87_576286_494453_1.jpg)

- expression: `guy in back left red shirt`
- tags: left/right/top/bottom, color/attribute, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.063` box `[33.5, 50.7, 295.3, 622.6]`
- adaptive IoU: `0.870` box `[0.6, 145.5, 71.8, 486.1]`
- head noun: `guy`
- candidate queries: `['guy in back left red shirt', 'guy']`
- candidate count by query: `{'guy': 3, 'guy in back left red shirt': 2}`

### HELPED `551172_567534_1`

![551172_567534_1](024_helped_base0.02_adapt0.95_551172_567534_1.jpg)

- expression: `dude in back`
- tags: same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.019` box `[180.5, 206.1, 399.4, 341.8]`
- adaptive IoU: `0.954` box `[201.8, 66.1, 351.5, 211.3]`
- head noun: `dude`
- candidate queries: `['dude in back', 'dude']`
- candidate count by query: `{'dude': 3}`

### HELPED `577725_1219171_0`

![577725_1219171_0](025_helped_base0.16_adapt0.95_577725_1219171_0.jpg)

- expression: `Man on far left on screen`
- tags: left/right/top/bottom, long relation expression, subject-object confusion, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.155` box `[93.8, 87.9, 633.8, 421.1]`
- adaptive IoU: `0.947` box `[117.3, 140.1, 247.5, 351.9]`
- head noun: `man`
- candidate queries: `['Man on far left on screen', 'man']`
- candidate count by query: `{'man': 4, 'Man on far left on screen': 1}`

### HELPED `554950_198290_2`

![554950_198290_2](026_helped_base0.16_adapt0.93_554950_198290_2.jpg)

- expression: `woman sitting`
- tags: subject-object confusion, same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.164` box `[39.9, 142.2, 280.8, 532.4]`
- adaptive IoU: `0.928` box `[190.7, 255.2, 361.7, 473.3]`
- head noun: `woman`
- candidate queries: `['woman sitting', 'woman']`
- candidate count by query: `{'woman': 3}`

### HELPED `580668_344471_2`

![580668_344471_2](027_helped_base0.00_adapt0.84_580668_344471_2.jpg)

- expression: `left car`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.000` box `[301.4, 162.9, 638.9, 387.7]`
- adaptive IoU: `0.837` box `[0.5, 164.8, 239.0, 388.5]`
- head noun: `car`
- candidate queries: `['left car', 'car']`
- candidate count by query: `{'left car': 2, 'car': 2}`

### HELPED `522288_211106_0`

![522288_211106_0](028_helped_base0.10_adapt0.97_522288_211106_0.jpg)

- expression: `person upper left`
- tags: left/right/top/bottom, same-class disambiguation
- route: `adaptive:spatial_only`
- baseline IoU: `0.095` box `[2.9, 2.2, 635.2, 497.6]`
- adaptive IoU: `0.966` box `[0.3, 0.6, 108.3, 277.2]`
- head noun: `person`
- candidate queries: `['person upper left', 'person']`
- candidate count by query: `{'person': 2, 'person upper left': 1}`

### HELPED `534419_1209881_2`

![534419_1209881_2](029_helped_base0.11_adapt0.96_534419_1209881_2.jpg)

- expression: `rt kid`
- tags: same-class disambiguation
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.109` box `[0.6, 111.4, 310.0, 495.4]`
- adaptive IoU: `0.959` box `[239.6, 160.0, 523.5, 458.7]`
- head noun: `kid`
- candidate queries: `['rt kid', 'kid']`
- candidate count by query: `{'kid': 2}`

### HURT `530629_213375_0`

![530629_213375_0](030_hurt_base0.89_adapt0.38_530629_213375_0.jpg)

- expression: `lady on front horse`
- tags: left/right/top/bottom, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.893` box `[105.8, 26.5, 366.7, 479.2]`
- adaptive IoU: `0.385` box `[126.8, 168.1, 325.5, 636.0]`
- head noun: `horse`
- candidate queries: `['lady on front horse', 'horse']`
- candidate count by query: `{'horse': 3, 'lady on front horse': 2}`

### HURT `538872_507614_0`

![538872_507614_0](031_hurt_base0.94_adapt0.00_538872_507614_0.jpg)

- expression: `tallest person`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.942` box `[413.5, 11.1, 553.9, 343.7]`
- adaptive IoU: `0.000` box `[263.1, 43.3, 344.2, 320.5]`
- head noun: `person`
- candidate queries: `['tallest person', 'person']`
- candidate count by query: `{'person': 5}`

### HURT `571648_481362_1`

![571648_481362_1](032_hurt_base0.98_adapt0.00_571648_481362_1.jpg)

- expression: `left smiling man`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.978` box `[132.9, 126.6, 293.4, 499.3]`
- adaptive IoU: `0.000` box `[11.9, 250.2, 65.5, 499.6]`
- head noun: `man`
- candidate queries: `['left smiling man', 'man']`
- candidate count by query: `{'man': 5}`

### HURT `575980_424789_0`

![575980_424789_0](033_hurt_base0.94_adapt0.19_575980_424789_0.jpg)

- expression: `front kid`
- tags: left/right/top/bottom, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.944` box `[44.5, 277.1, 203.3, 489.9]`
- adaptive IoU: `0.192` box `[41.5, 54.3, 204.1, 366.9]`
- head noun: `kid`
- candidate queries: `['front kid', 'kid']`
- candidate count by query: `{'kid': 2}`

### HURT `532376_194591_1`

![532376_194591_1](034_hurt_base0.93_adapt0.40_532376_194591_1.jpg)

- expression: `man in doorway`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.933` box `[311.9, 124.3, 418.4, 421.3]`
- adaptive IoU: `0.399` box `[262.4, 26.4, 460.1, 412.0]`
- head noun: `man`
- candidate queries: `['man in doorway', 'man']`
- candidate count by query: `{'man in doorway': 1, 'man': 3}`

### HURT `561590_186142_1`

![561590_186142_1](035_hurt_base0.94_adapt0.00_561590_186142_1.jpg)

- expression: `man right`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.941` box `[376.9, 14.5, 510.1, 372.6]`
- adaptive IoU: `0.000` box `[512.3, 33.1, 602.7, 370.7]`
- head noun: `man`
- candidate queries: `['man right', 'man']`
- candidate count by query: `{'man': 5}`

### HURT `554950_200400_1`

![554950_200400_1](036_hurt_base0.91_adapt0.00_554950_200400_1.jpg)

- expression: `man`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.911` box `[39.9, 142.8, 280.9, 533.7]`
- adaptive IoU: `0.000` box `[393.7, 328.9, 423.0, 414.9]`
- head noun: `man`
- candidate queries: `['man']`
- candidate count by query: `{'man': 3}`

### HURT `571563_474473_2`

![571563_474473_2](037_hurt_base0.71_adapt0.06_571563_474473_2.jpg)

- expression: `middle person blue vest`
- tags: color/attribute, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.710` box `[256.8, 68.2, 394.8, 347.5]`
- adaptive IoU: `0.065` box `[146.5, 55.0, 272.9, 357.5]`
- head noun: `person`
- candidate queries: `['middle person blue vest', 'person']`
- candidate count by query: `{'person': 4, 'middle person blue vest': 1}`

### HURT `580668_2151630_2`

![580668_2151630_2](038_hurt_base0.95_adapt0.31_580668_2151630_2.jpg)

- expression: `MAN SITTING ON BENCH`
- tags: subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.953` box `[385.1, 205.4, 512.9, 414.2]`
- adaptive IoU: `0.307` box `[185.3, 247.3, 555.2, 408.8]`
- head noun: `bench`
- candidate queries: `['MAN SITTING ON BENCH', 'bench']`
- candidate count by query: `{'bench': 2, 'MAN SITTING ON BENCH': 1}`

### HURT `530903_514054_1`

![530903_514054_1](039_hurt_base0.92_adapt0.02_530903_514054_1.jpg)

- expression: `man with glasses`
- tags: subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.919` box `[316.6, 114.5, 498.8, 409.7]`
- adaptive IoU: `0.019` box `[349.8, 138.1, 400.0, 160.2]`
- head noun: `man`
- candidate queries: `['man with glasses', 'man']`
- candidate count by query: `{'man with glasses': 1, 'man': 3}`

### HURT `576286_465887_1`

![576286_465887_1](040_hurt_base0.95_adapt0.06_576286_465887_1.jpg)

- expression: `guy on the left with the bat`
- tags: left/right/top/bottom, long relation expression, subject-object confusion, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.949` box `[33.8, 50.7, 295.6, 622.7]`
- adaptive IoU: `0.063` box `[133.3, 445.9, 189.6, 615.5]`
- head noun: `bat`
- candidate queries: `['guy on the left with the bat', 'bat']`
- candidate count by query: `{'bat': 2, 'guy on the left with the bat': 1}`

### HURT `567008_1678379_2`

![567008_1678379_2](041_hurt_base0.98_adapt0.10_567008_1678379_2.jpg)

- expression: `woman corner lower right`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.985` box `[376.8, 5.7, 638.7, 477.7]`
- adaptive IoU: `0.101` box `[504.3, 153.6, 601.2, 281.0]`
- head noun: `woman`
- candidate queries: `['woman corner lower right', 'woman']`
- candidate count by query: `{'woman': 5}`

### HURT `563364_1201992_1`

![563364_1201992_1](042_hurt_base0.96_adapt0.00_563364_1201992_1.jpg)

- expression: `middle girl black tee & jeans`
- tags: color/attribute, proposal miss
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.958` box `[281.5, 50.7, 362.2, 254.5]`
- adaptive IoU: `0.000` box `[87.7, 38.5, 181.8, 257.2]`
- head noun: `girl`
- candidate queries: `['middle girl black tee & jeans', 'girl']`
- candidate count by query: `{'girl': 5}`

### HURT `573476_1713014_2`

![573476_1713014_2](043_hurt_base0.94_adapt0.00_573476_1713014_2.jpg)

- expression: `adult male center right`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.936` box `[327.3, 16.6, 550.6, 250.6]`
- adaptive IoU: `0.000` box `[546.4, 200.4, 639.0, 286.3]`
- head noun: `adult`
- candidate queries: `['adult male center right', 'adult']`
- candidate count by query: `{'adult': 3}`

### HURT `529376_459111_2`

![529376_459111_2](044_hurt_base0.94_adapt0.23_529376_459111_2.jpg)

- expression: `woman in white shirt close to us`
- tags: color/attribute, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.936` box `[86.6, 123.7, 358.6, 636.5]`
- adaptive IoU: `0.225` box `[87.2, 226.6, 234.6, 439.6]`
- head noun: `woman`
- candidate queries: `['woman in white shirt close to us', 'woman']`
- candidate count by query: `{'woman in white shirt close to us': 1, 'woman': 1}`

### HURT `563364_1243600_0`

![563364_1243600_0](045_hurt_base0.66_adapt0.37_563364_1243600_0.jpg)

- expression: `left lady in brown dress`
- tags: left/right/top/bottom, color/attribute, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.660` box `[87.7, 38.6, 180.9, 256.4]`
- adaptive IoU: `0.368` box `[15.6, 53.3, 108.2, 257.2]`
- head noun: `lady`
- candidate queries: `['left lady in brown dress', 'lady']`
- candidate count by query: `{'lady': 5}`

### HURT `560155_501662_2`

![560155_501662_2](046_hurt_base0.98_adapt0.17_560155_501662_2.jpg)

- expression: `player`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.984` box `[174.0, 26.8, 480.7, 388.4]`
- adaptive IoU: `0.171` box `[67.6, 0.3, 296.4, 215.5]`
- head noun: `player`
- candidate queries: `['player']`
- candidate count by query: `{'player': 2}`

### HURT `566612_1754619_2`

![566612_1754619_2](047_hurt_base0.97_adapt0.02_566612_1754619_2.jpg)

- expression: `guy holding white hat`
- tags: color/attribute, subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.972` box `[89.4, 38.8, 244.9, 557.0]`
- adaptive IoU: `0.021` box `[236.1, 111.0, 379.4, 600.2]`
- head noun: `guy`
- candidate queries: `['guy holding white hat', 'guy']`
- candidate count by query: `{'guy': 3, 'guy holding white hat': 1}`

### HURT `576286_465887_0`

![576286_465887_0](048_hurt_base0.95_adapt0.07_576286_465887_0.jpg)

- expression: `left guy, organge`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.951` box `[33.3, 51.1, 295.9, 623.8]`
- adaptive IoU: `0.072` box `[0.6, 145.5, 71.8, 486.1]`
- head noun: `guy`
- candidate queries: `['left guy, organge', 'guy']`
- candidate count by query: `{'guy': 3}`

### HURT `569255_478098_0`

![569255_478098_0](049_hurt_base0.92_adapt0.00_569255_478098_0.jpg)

- expression: `woman with black blanket or shawl`
- tags: color/attribute, long relation expression, subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.924` box `[486.3, 148.0, 609.6, 335.5]`
- adaptive IoU: `0.000` box `[324.7, 122.5, 455.8, 281.2]`
- head noun: `woman`
- candidate queries: `['woman with black blanket or shawl', 'woman']`
- candidate count by query: `{'woman': 5}`

### HURT `564349_477407_1`

![564349_477407_1](050_hurt_base0.96_adapt0.27_564349_477407_1.jpg)

- expression: `guy dragging kids :D`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.958` box `[183.9, 101.1, 356.5, 496.3]`
- adaptive IoU: `0.268` box `[125.3, 323.2, 327.2, 561.6]`
- head noun: `guy`
- candidate queries: `['guy dragging kids :D', 'guy']`
- candidate count by query: `{'guy dragging kids :D': 4, 'guy': 1}`

### HURT `575980_473060_2`

![575980_473060_2](051_hurt_base0.73_adapt0.03_575980_473060_2.jpg)

- expression: `kid standing`
- tags: subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.729` box `[40.2, 54.1, 204.6, 367.5]`
- adaptive IoU: `0.033` box `[45.2, 277.4, 202.5, 489.7]`
- head noun: `kid`
- candidate queries: `['kid standing', 'kid']`
- candidate count by query: `{'kid': 2}`

### HURT `560155_501662_0`

![560155_501662_0](052_hurt_base0.97_adapt0.13_560155_501662_0.jpg)

- expression: `blue guy`
- tags: color/attribute, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.973` box `[173.5, 26.8, 485.0, 389.1]`
- adaptive IoU: `0.132` box `[314.5, 78.7, 420.7, 216.3]`
- head noun: `blue`
- candidate queries: `['blue guy', 'blue']`
- candidate count by query: `{'blue': 2, 'blue guy': 2}`

### HURT `534166_195730_0`

![534166_195730_0](053_hurt_base0.97_adapt0.06_534166_195730_0.jpg)

- expression: `left woman`
- tags: left/right/top/bottom, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.971` box `[43.1, 132.3, 251.1, 425.5]`
- adaptive IoU: `0.055` box `[83.0, 162.7, 115.6, 263.1]`
- head noun: `woman`
- candidate queries: `['left woman', 'woman']`
- candidate count by query: `{'woman': 5}`

### HURT `530629_213375_1`

![530629_213375_1](054_hurt_base0.90_adapt0.00_530629_213375_1.jpg)

- expression: `horse rider closest to us`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.900` box `[104.0, 26.7, 367.2, 479.1]`
- adaptive IoU: `0.000` box `[431.2, 217.2, 613.6, 518.1]`
- head noun: `horse`
- candidate queries: `['horse rider closest to us', 'horse']`
- candidate count by query: `{'horse': 3, 'horse rider closest to us': 2}`

### HURT `575980_473060_0`

![575980_473060_0](055_hurt_base0.73_adapt0.03_575980_473060_0.jpg)

- expression: `standing kid`
- tags: subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.727` box `[40.7, 54.1, 204.5, 367.2]`
- adaptive IoU: `0.033` box `[45.2, 277.4, 202.5, 489.7]`
- head noun: `kid`
- candidate queries: `['standing kid', 'kid']`
- candidate count by query: `{'kid': 2}`

### HURT `532260_1254525_1`

![532260_1254525_1](056_hurt_base0.92_adapt0.00_532260_1254525_1.jpg)

- expression: `ump`
- tags: reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.922` box `[160.1, 96.2, 243.1, 377.1]`
- adaptive IoU: `0.000` box `[261.4, 201.7, 374.0, 371.2]`
- head noun: `ump`
- candidate queries: `['ump']`
- candidate count by query: `{'ump': 4}`

### HURT `556176_535539_0`

![556176_535539_0](057_hurt_base0.94_adapt0.05_556176_535539_0.jpg)

- expression: `kid in brown`
- tags: color/attribute, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.939` box `[149.6, 68.4, 282.4, 329.5]`
- adaptive IoU: `0.047` box `[263.6, 66.3, 492.3, 331.0]`
- head noun: `kid`
- candidate queries: `['kid in brown', 'kid']`
- candidate count by query: `{'kid': 2}`

### HURT `530629_214185_1`

![530629_214185_1](058_hurt_base0.91_adapt0.00_530629_214185_1.jpg)

- expression: `girl in pink tank top`
- tags: left/right/top/bottom, color/attribute, reranker misselection
- route: `adaptive:spatial_only`
- baseline IoU: `0.907` box `[477.1, 125.1, 605.6, 406.8]`
- adaptive IoU: `0.000` box `[179.0, 102.9, 310.0, 251.9]`
- head noun: `girl`
- candidate queries: `['girl in pink tank top', 'girl']`
- candidate count by query: `{'girl in pink tank top': 3, 'girl': 2}`

### HURT `564349_477407_0`

![564349_477407_0](059_hurt_base0.94_adapt0.23_564349_477407_0.jpg)

- expression: `man with blue backpack`
- tags: color/attribute, subject-object confusion, reranker misselection
- route: `adaptive:combined(d=0.4,clip=0.6,sp=0.0)`
- baseline IoU: `0.940` box `[184.6, 100.2, 353.2, 493.7]`
- adaptive IoU: `0.226` box `[235.0, 154.9, 339.8, 295.8]`
- head noun: `backpack`
- candidate queries: `['man with blue backpack', 'backpack', 'blue backpack']`
- candidate count by query: `{'blue backpack': 1, 'man with blue backpack': 2, 'backpack': 2}`

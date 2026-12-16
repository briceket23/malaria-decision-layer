# Model verification

Archive: `D:\malariaaggregation\malaria_france_data_set\Plasmodium-v1.zip\Plasmodium-v1`  
`mag` 3.0.0 build 8d3140ff57, `MAX_DET` 3000  
Device: `0`

**1 of 3 checkpoint(s) failed: yolov5x**

| name | classes | loader | boxes/field | at cap | verdict |
|---|---|---|---|---|---|
| rtdetr | 9 | RTDETR | 300.0 | 0/20 | ok |
| yolov5x | 9 | yolov5-repo | 2724.3 | 5/20 | **FAIL** |
| yolov8x | 9 | YOLO | 1141.7 | 0/20 | ok |

### rtdetr

- `D:\malariaaggregation\malaria_france_data_set\models\models\rt-detr\model.pt`
- sha256 `6b5df5bfc433b6faa1cba32cb35589321ccf4fff1e9d5293366bedde23c428c8`
- driven at conf=0.001, iou=1.0, max_det=3000 (mag's own operating point)
- scores: median 0.0939, max 0.9839

### yolov5x

- `D:\malariaaggregation\malaria_france_data_set\models\models\yolov5\model.pt`
- sha256 `1810d0797ed0884905bf50377e6a299994fb2e93d8f9358ea2b7370f650b86b8`
- driven at conf=0.001, iou=1.0, max_det=3000 (mag's own operating point)
- scores: median 0.9528, max 0.9856
- cap probe at max_det=30,000: **565 boxes discarded** (3.6%); R6/R6b density +2.0%
- discarded tail: RBC 555, platelet 7, P_vivax 2, WBC 1
- a non-binding cap for this checkpoint: `MAX_DET = 6,580`

**Problems:**

- 5 of 20 fields returned exactly 3000 boxes (max_det)

### yolov8x

- `D:\malariaaggregation\malaria_france_data_set\models\models\yolov8\model.pt`
- sha256 `8f014a52219f3efb9ca2ac1e525c28c7f3e30a784cec397337711860e01727c7`
- driven at conf=0.001, iou=1.0, max_det=3000 (mag's own operating point)
- scores: median 0.9559, max 0.9759

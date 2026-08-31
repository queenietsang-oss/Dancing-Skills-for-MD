# 🕺 MD 舞蹈/表演系列 — 規劃藍圖 (Queenie 願景)

**日期:** 2026-08-31 (晚)
**來源:** Queenie 口述:「Catwalk on T Stage, Disco Dance, Break Dance, Slow motion performance」
**狀態:** 📋 已 pre-train 願景 (技術方向已立), 等細佬 training + 真鴨到手 implement

---

## 願景: 唔止「識行」, 係「識表演」

Queenie 想挑戰 MD 唔止係陪伴機械人, 識整識移動, 仲要**識表演各種舞蹈/動作** — 將佢由「功能」推向「藝術/表達」。

## 舞蹈系列清單

| 表演 | 描述 | 需要 policy | 現有? |
|---|---|---|---|
| **Catwalk (T Stage)** | 直線優雅步態, 有姿態 | 直線性 reward + 頭部姿勢 | ❌ 未有 (要 train) |
| **Disco Dance** | 迪斯科舞步 (左右跳/轉圈) | 節奏性 footwork policy | ❌ 未有 |
| **Break Dance** | 霹靂舞 (複雜 footwork) | 專用 vv policy | ❌ 未有 |
| **Slow motion** | 慢動作表演, 有控制優雅 | 慢速平滑 command + 穩定性 | ⚡ 現有 policy 可試 (慢 command) |

## 技術評估 (本地 batch_eval)

現有官方 pretrained (roughwalk/moonwalk) **唔係舞蹈型** — 係「movement」類:
- roughwalk/moonwalk: 全能步行, 但唔係為「姿勢/節奏」而設
- **做舞蹈需要專用 policy**, 要喺 reward 加「節奏」「姿勢」「直線」等條件

**Slow-mo 例外:** 慢動作因為唔使高速平衡, 現有 stable policy (roughwalk) 可能有潛力用「慢速平滑 command」模擬。

## 策略 (兩個階段)

### 階段一: 探索 (現有 policy, 我 Mini 本地做)
- 用 command「節奏序列」砌舞步 (disco 左右跳/轉圈), 睇現有 policy 有幾多舞蹈潛力
- 測 slow-mo (慢速 smoothing command) 用 roughwalk 做唔做到
- 產出: 舞蹈能力評估, 邊類動作要 train 先做到

### 階段二: 訓練 (細佬 GT GPU / HF Jobs)
- 同細佬規劃 train 各款舞蹈 policy:
  - Catwalk: reward 加「直線性 + 頭部姿態」, 基於 Velocity 或自建
  - Disco: 節奏性 footwork
  - Break dance: 複雜步法
- 每人隻鴨可以 train 唔同舞種 (一人 catwalk, 一人 disco, 分享)

## 而家狀態 (已 pre-train 咗)

- ✅ 方向同願景已立 (呢份規劃)
- ✅ 技術理解已通 (控制 API / obs contract / 點 train / 點評估)
- ✅ 本地評估 pipeline 已有 (batch_eval / dance_explore / catwalk_eval)
- ⏳ 細佬 training env 裝好 → 試 train 第一款舞蹈 policy
- ⏳ 真鴨 (聖誕) → implement 落真鴨 + 配 robot.sound 做「節拍」

## 願景總結

> Queenie 要嘅唔止係「識行」嘅鴨, 係「識在 T 台上行 catwalk、識跳 disco、識玩 break dance、識以 slow motion 表演」嘅鴨。
> 我哋要用 RL 將舞蹈 train 出嚟, 令機械鴨由「移動工具」變成「表演藝術品」。

---

*舞蹈系列 · 由功能走向藝術, 由移動走向表演 — 先 pre-train 願景, 後 implement。*

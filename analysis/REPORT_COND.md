# Bericht: Tactile-Conditioned ACT (`act_C`, Branch `tactile-cond`)

## 1. Versuchsaufbau

- **Idee:** Statt 23 rohe Taktil-Features neben dem `3×180×320`-Bild in ACT einzuspeisen, verdichtet ein **kausaler Gewichts-Schätzer** die letzten **15 Frames** (`[max(0, t-14), t]`) der 23 Tactile-Features zu einem einzelnen Skalar **`p_heavy(t) ∈ [0, 1]`**.
- **Leckfreies Training pro Fold:** `StandardScaler` + `LogisticRegression` auf Frames in `[lift_start_rel, branch_frame_rel)` der Train-Episoden.
  - **Train-Episoden:** 5-fold stratifizierte **Out-of-Fold**-Vorhersagen (damit ACT realistische, leicht unsichere Werte sieht).
  - **Test-Episoden:** Modell auf dem gesamten Train-Fold.
- **Lokale Datensätze:** `processed/box_tactile_cond_foldA` und `processed/box_tactile_cond_foldB` (`observation.state`: `11` Gelenke + `p_heavy(t)` = **12-dim**, identische 78 Episoden / 33.722 Frames / Videos / Actions wie `box_notactile`, bit-genau paritätsgeprüft & per `LeRobotDataset` verifiziert; nicht auf HF hochgeladen).
- **Training:** `act_C` mit **exakt denselben Hyperparametern** wie `act_T` und `act_N` (`50.000` Steps, `bs=8`, `lr=1e-5`, `chunk_size=100`), **2 Folds × 3 Seeds (`1000, 1001, 1002`) = 6 Runs**, alle 6 erfolgreich (`COMPLETED 0:0`, ~1h 58m/Run auf L20).

---

## 2. Genauigkeit des kausalen Gewichts-Schätzers (`p_heavy(t)`)

| Fold | `div_onset` | Test `Acc@Div` `[Wilson 95%-KI]` | Test `H / N` (@Div) | Test `Acc@Br` | Ø `p_heavy` Test (`H` / `N`) | Train-OOF `Acc@Div` |
|---|---:|---|---:|---:|---:|---:|
| **`foldA`** | `+16 fr` | **`0,946`** (`35/37`) `[0,823, 0,985]` | `1,00 / 0,90` | `0,919` (`34/37`) | `0,987 / 0,144` | `1,000` (`41/41`) |
| **`foldB`** | `+29 fr` | **`0,927`** (`38/41`) `[0,806, 0,975]` | `0,95 / 0,90` | `0,902` (`37/41`) | `0,958 / 0,081` | `0,919` (`34/37`) |
| **Gepoolt** | — | **`0,936`** (`73/78`) | — | **`0,910`** (`71/78`) | — | — |

Der reine Tactile-Schätzer funktioniert **auf beiden Folds hervorragend (>92 %)** — inklusive `foldB`, wo alle End-to-End-Policies stark einbrechen.

---

## 3. Vergleich über 3 Seeds (`1000, 1001, 1002`): `act_C` vs. `act_T` vs. `act_N`

### Mittelwert und Spannweite (`min–max`) über alle 3 Seeds

| Variante / Fold | `Acc@Div` Mittel (Spannweite) | `Acc@Br` Mittel (Spannweite) |
|---|---|---|
| **`act_C_foldA`** | **`0,811`** (`0,757–0,892`) | **`0,892`** (`0,838–0,946`) |
| `act_T_foldA` | `0,766` (`0,676–0,811`) | `0,775` (`0,649–0,838`) |
| `act_N_foldA` | `0,667` (`0,649–0,703`) | `0,649` (`0,595–0,730`) |
| `act_C_foldB` | `0,504` (`0,488–0,512`) | `0,512` (`0,488–0,537`) |
| **`act_T_foldB`** | **`0,528`** (`0,512–0,537`) | **`0,569`** (`0,537–0,610`) |
| `act_N_foldB` | `0,504` (`0,488–0,512`) | `0,504` (`0,488–0,512`) |
| **`act_C` (gepoolt, 234 Ep.-Evals)** | **`0,650`** (`0,628–0,679`) `[0,539, 0,746]` | **`0,692`** (`0,679–0,705`) `[0,583, 0,784]` |
| `act_T` (gepoolt, 234 Ep.-Evals) | `0,641` (`0,590–0,667`) `[0,530, 0,739]` | `0,667` (`0,590–0,718`) `[0,556, 0,761]` |
| `act_N` (gepoolt, 234 Ep.-Evals) | `0,581` (`0,564–0,603`) `[0,470, 0,684]` | `0,573` (`0,538–0,615`) `[0,462, 0,676]` |

*Die Wilson-95%-Intervalle rechnen mit `n = 78` eindeutigen Episoden, weil die 3 Seeds dieselben Episoden erneut auswerten. Die Streuung zwischen Seeds und Sessions decken sie nicht ab.*

### Unterschied pro Seed (gepoolt, `n = 78`, `Acc@Div`, exakter McNemar)

| Seed | `act_C` vs. `act_N` (`Δ` / `p`) | `act_T` vs. `act_N` (`Δ` / `p`) | `act_C` vs. `act_T` (`Δ` / `p`) |
|---:|---|---|---|
| **`1000`** | `0,679` vs. `0,564` (**`+11,5 pp`**, `b=9/c=0`, **`p=0,0039`**) | `0,667` vs. `0,564` (`+10,3 pp`, `b=8/c=0`, `p=0,0078`) | `0,679` vs. `0,667` (`+1,3 pp`, `p=1,0000`) |
| **`1001`** | `0,628` vs. `0,603` (`+2,6 pp`, `b=3/c=1`, `p=0,6250`) | `0,667` vs. `0,603` (`+6,4 pp`, `b=5/c=0`, `p=0,0625`) | `0,628` vs. `0,667` (`-3,8 pp`, `p=0,2500`) |
| **`1002`** | `0,641` vs. `0,577` (`+6,4 pp`, `b=6/c=1`, `p=0,1250`) | `0,590` vs. `0,577` (`+1,3 pp`, `b=6/c=5`, `p=1,0000`) | `0,641` vs. `0,590` (`+5,1 pp`, `p=0,1250`) |

---

## 4. Kausale Perturbationen bei `act_C` (`dim 11 = p_heavy`)

| Run | `Acc@Div` (`H / N`) | `flip_cond@Div` (`to_opp`) | `cond_0.5@Div` | `oracle@Div` | `flip_cond@Br` (`to_opp`) | `oracle@Br` |
|---|---:|---:|---:|---:|---:|---:|
| `act_C_foldA_s1000` | `0,892` (`1,00 / 0,80`) | **`0,243`** (`0,297`) | `0,081` | **`0,973`** | **`0,486`** (`0,486`) | **`0,973`** |
| `act_C_foldA_s1001` | `0,757` (`0,94 / 0,60`) | **`0,270`** (`0,459`) | `0,081` | `0,784` | **`0,459`** (`0,568`) | **`0,919`** |
| `act_C_foldA_s1002` | `0,784` (`1,00 / 0,60`) | **`0,135`** (`0,297`) | `0,027` | `0,811` | **`0,514`** (`0,568`) | **`0,919`** |
| `act_C_foldB_s1000` | `0,488` (`0,00 / 0,95`) | `0,000` (`0,512`) | `0,000` | `0,488` | `0,024` (`0,537`) | `0,488` |
| `act_C_foldB_s1001` | `0,512` (`0,00 / 1,00`) | `0,024` (`0,512`) | `0,000` | `0,512` | `0,049` (`0,537`) | `0,512` |
| `act_C_foldB_s1002` | `0,512` (`0,00 / 1,00`) | `0,024` (`0,512`) | `0,024` | `0,512` | `0,073` (`0,537`) | `0,537` |

*(Zum Vergleich `act_T_foldA`: `Swap@Div = 0,000–0,216`, `Swap@Br = 0,054–0,162`.)*

---

## 5. Referenz: Posen-Baseline ohne Bild und Taktil

Nearest-Centroid-Klassifikator auf `observation.state[0:11]` in einem einzigen Frame, Standardisierung und Klassenmittel nur aus dem Train-Fold (`scripts/pose_baseline.py`):

| Frame | `foldA` | `foldB` | Gepoolt `[Wilson 95%-KI]` | `H / N` (gepoolt) |
|---|---:|---:|---|---:|
| `grasp_start_rel` | `0,811` (`30/37`) | `0,902` (`37/41`) | **`0,859`** (`67/78`) `[0,765, 0,919]` | `0,89 / 0,83` |
| `lift_start_rel` | `0,757` (`28/37`) | `0,878` (`36/41`) | **`0,821`** (`64/78`) `[0,721, 0,890]` | `0,81 / 0,83` |

- Die Pose verrät die Klasse schon beim Griffbeginn, also vor dem Anheben. Das passt zur Vermischung von Session und Klasse und kann nicht vom Gewicht beim Heben stammen.
- Gepoolt liegt die Baseline über allen ACT-Varianten (`0,581–0,650` `Acc@Div`). Die Genauigkeit allein belegt daher keine Taktil-Nutzung; aussagekräftiger sind die Perturbationen in Abschnitt 4.
- Auf `foldB` überträgt sich die Pose gut auf die Test-Sessions. Ein Domain-Shift der statischen Pose allein erklärt den Kollaps der Policies dort also nicht; die Ursache ist offen.

---

## 6. Kernaussagen

1. **Auf `foldA` nutzt `act_C` das Taktilsignal deutlich stärker und kausaler als `act_T`:** Über alle 3 Seeds steigt `Acc@Div` von **`0,667` (`act_N`) → `0,766` (`act_T`) → `0,811` (`act_C`)** und `Acc@Br` sogar von **`0,649` → `0,775` → `0,892`** (`+24,3 pp` über `act_N`!). Noch klarer zeigt sich der Effekt im Kausaltest: **`flip_cond@Br` liegt bei `45,9–51,4 %`** (rund **3–4× höher** als `Swap@Br` bei `act_T` mit `5,4–16,2 %`), und mit `cond_oracle` erreicht `act_C_foldA` **`91,9–97,3 %`** am Branch (`97,3 %` bei `s1000` schon am `divergence_onset`).
2. **Auf `foldB` kollabieren alle Policies, die Ursache ist offen:** Trotz **`92,7 %`** Genauigkeit des Taktil-Schätzers kollabieren **alle** drei Varianten (`act_N`, `act_T`, `act_C`) auf `foldB` Richtung `normal` (`H = 0,00–0,05`, `N = 0,95–1,00`) — selbst wenn `cond_oracle` das exakte Label `1,0` übergibt (`oracle@Div = 0,488–0,512`, `flip_cond@Div = 0,000–0,024`). Die statische Pose allein erklärt den Kollaps nicht (Abschnitt 5); Bild und Bewegungsverlauf sind noch zu prüfen.
3. **Gesamt über alle 3 Seeds (`234` Episode-Evaluierungen je Variante):** Sowohl `act_C` (**`0,650`** `Acc@Div` / **`0,692`** `Acc@Br`) als auch `act_T` (**`0,641`** / **`0,667`**) liegen konsistent vor `act_N` (**`0,581`** / **`0,573`**) — in **allen 3 Seeds** einzeln ist `act_C >= act_N` (`+11,5`, `+2,6`, `+6,4 pp`) und `act_T >= act_N` (`+10,3`, `+6,4`, `+1,3 pp`).

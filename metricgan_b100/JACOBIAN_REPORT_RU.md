# MetricGAN+: полная производная нелинейного шумоподавления (B100)

**Отрицательный результат.** Один точный градиентный шаг заметно уменьшает ошибку повторного шумоподавления, но практически не улучшает исходную смесь. Не продвигаем новый вариант.

## Механизм

Нативный MetricGAN+ использует зависящую от входа нейронную маску. В прежнем диагональном приближении локальное обратное проведение ошибки предполагает маску фиксированной. Здесь считаем всю цепочку:

F(u) = RMSNorm(D_raw(a*u)); r = F(u) - RMSNorm(Y); g = J^T r / n.

где u=U/RMS(U), U — ранее полученная V1 оценка, a=RMS(U) — prior исходного уровня, не его истинное измерение. D_raw — штатные STFT, log magnitude, замороженный BLSTM mask, expm1, фаза и ISTFT до peak normalize. RMS-normalization оставляет только форму, как требует метрика пользователя. 

Из g удаляем радиальное направление u, нормируем v к ||u||, и вычисляем точный Jv через torch autograd. Это полный VJP/JVP (без хранения плотной матрицы Якоби); **не** решение многомерной системы Гаусса–Ньютона. Одна относительная величина шага t выбирается минимизацией ||r+t Jv||²+0.05 t²||r||² с trust-radius. Проверяется действительное уменьшение forward residual на штатном операторе; максимум одно деление шага пополам. Выход сохраняет RMS наблюдаемого Y, не утверждает абсолютную громкость. Ни истинный X, ни маска X не нужны на inference.

Это проверка конкретного механизма и одного ограниченного шага, не утверждение невозможности всех нелинейных оптимизаторов.

## Протокол и точность

Официальный frozen MetricGAN+ 16 kHz, Apache-2.0, pinned a196ce26b3bdace6fa1d819017584bdbcce462a8, checkpoint SHA256 147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f, https://huggingface.co/speechbrain/metricgan-plus-voicebank/tree/a196ce26b3bdace6fa1d819017584bdbcce462a8 . Старый frozen V1 fold0, исходные FIT/CAL и OOF группы не пересекаются. 16 CAL (12 noisy/4 clean, 16 дикторов/12 физических фонов); отдельные 32 внутреннего TRAIN OOF (24 noisy/8 clean, 32 диктора/24 физ. фона), выбранные по метаданным. По половине native и quiet предварительного RMS [-46,-30] dBFS, одна запись на источник, не новая синтетика/фон. Ни B94/B99/AMI/VAL34/OPEN_DEV, ни другие тесты не открывались. Внутренний исследовательский OOF, не новое внешнее подтверждение.

48/48 exact autograd JVP и VJP, без fallback. Native differentiable output shape equivalence RMS difference ≤1.081e−6, adjoint relative mismatch ≤2.370e−6. Численная проверка первой CAL записи изменила лишь epsilon finite secant после первоначального расхождения: at eps .001 mismatch 17.5%, at .0001 1.66%, at .00003 .352%, exact adjoint equality и сходимость подтверждены до любых истинных оценок/OOF. Точный алгоритм, Rshape метрика, источники и радиусы не изменились; подробность в JACOBIAN_PRE.md. 103.3 sec CPU one thread, approximate working RSS 438 MiB. CAL chosen radius .04 (all three ties because natural linearized step smaller); frozen artifact SHA256 bec98fb01063649319b41db598791d1b5a7296165993b93df51b5520ef62f19a before OOF. No training new network or new model weights. 

## Результат noisy OOF (n=24)

| Метод | Точная same-RMS ошибка формы, % | Медиана исправленной квадратной ошибки, % | Forward RMS discrepancy | SI-SDR Δ, dB | severe harm vs Y |
|---|---:|---:|---:|---:|---:|
| Y unchanged | 83.0435 | 0 | .2796 | 0 | 0 |
| V1 (shape) | 76.8246 | 22.3141 | .2178 | +2.4207 | 6 |
| V1 + diagonal1 | 80.0518 | 19.8874 | .1696 | +2.1861 | 6 |
| V1 + diag bounded .04 | 77.6701 | 21.4890 | .1835 | +2.3730 | 6 |
| V1 + full J step | 76.8241 | 22.3203 | .1946 | +2.4211 | 6 |

Median paired full−V1 squared correction gain +.00331 percentage points [−.00089,+.00994]; reduction in actual equal-RMS error +.00147 percentage points, not meaningful. Median paired forward reduction .02679 [ .00942,.04911 ], so forward consistency significantly improves in this sample without true recovery. Median full accepted relative waveform step .171%, uncapped diagonal 8.70%, capped 4%. All 24 noisy full steps accepted by forward check, but 6 inherited severe failures (all quiet V1 cases) remain. Full versus diagonal1 paired median squared shape gain +1.98pp [−.41,5.06], versus capped diagonal +.68pp [−.33,1.89]; neither establishes superiority, diagonal itself worsens V1 raw shape. 

Raw error, not scale-suppressed: Y 128.40%, V1 raw 117.30% (level MAE8.46dB); V1 observed-RMS shape 127.597%, full 127.592% (both level MAE7.18dB). No absolute input-level recovery. Clean8: V1 44.9310→44.9310% full, no severe harm. No independent external or physical room claim.

**Conclusion:** full mask derivative and trustworthy numerical gradient do not fix ambiguity of the inverse. A one-dimensional full gradient can be very small because the local response along its proposed direction is strong. This is not a measured condition number of J, nor a proof against all possible methods. But it clearly shows that minimizing normalized D(Xhat)-Y is not enough to reconstruct X, and this particular bounded method fails the predeclared useful gain. Stop, no retuning on OOF or newer groups.

## Local reproduction

Prior source metricgan_core.py and metricgan_shape_core.py with exact official frozen checkpoint; compute y from independently authorized input mixtures for education/research. Load independent local V1 state, infer b=v1.predict(y)['hybrid_Yonly'], u=unit(b), a=rms(b); call jacobian_core.direction(n,u,a,y), then full_candidate(n,u,y,a,d,tau). Its unit vector output may be multiplied by observed RMS(y). Use independent CAL donors to select tau and evaluate only once on separately grouped OOF. The source module does not access originals or real masks; data steward is responsible for authorized nonmusical source grouping. No learned estimator, tuning state, source identifiers, data files, original WAVs, or official model binary are distributed. 

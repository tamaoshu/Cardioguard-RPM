# Формула SQI (оновлення після Сесії 3)

## Legacy / default (`post_filter`) — колишня «формула 2.2»

На відфільтрованому вікні \(x[n]\) (Баттерворт 0,5–8 Гц):

\[
\mathrm{SQI}_{\mathrm{band}}
= \frac{\sum_{f \in [0{,}5,\,8]} P_{\mathrm{Welch}}(f)}
       {\sum_{f} P_{\mathrm{Welch}}(f)}
\]

з жорстким нулем, якщо \(\max|x| \ge 5\). У коді:
`ai-dsp-service/app/dsp_pipeline.compute_sqi`.

Ця величина після смугового фільтра близька до 1 для майже всіх вікон, тому
поріг `SQI < 0.45` у проді майже ніколи не спрацьовує як бар'єр шуму.

## Опція (`pre_filter_ksqi`) — прийнята за OOF seed 42

На **сирому** (до інференс-фільтра) вікні \(r[n]\):

\[
\mathrm{kSQI} = \mathrm{Kurtosis}_{\mathrm{Fisher,\,unbiased}}(r)
\]

Надійність для Java (`sqi-min = 0.45`) кодується як

\[
\mathrm{SQI}_{\mathrm{mapped}}
=
\begin{cases}
1, & \mathrm{kSQI} \ge \tau_{\mathrm{kSQI}} \\
0, & \mathrm{kSQI} < \tau_{\mathrm{kSQI}}
\end{cases}
\]

де \(\tau_{\mathrm{kSQI}} = 1.9936138513636577\) — поріг Юдена лише з OOF
seed 42 (`results_new/sqi/alignment.json`). Увімкнення: `SQI_MODE=pre_filter_ksqi`.
Типовий режим лишається `post_filter`.

Джерела рішення: `results_new/sqi/decision.json`, `summary.csv`, `alerts.csv`.

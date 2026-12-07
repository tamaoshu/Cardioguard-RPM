# Навантажувальне тестування Backpressure

Методика: асинхронна симуляція черги ``BackpressureQueue`` (політика Drop-Oldest,
``maxsize=200``) з продюсером 60 кадрів/с
і споживачем 20 кадрів/с протягом 20 с.

Це відтворює контракт ai-dsp-service: при перевищенні швидкості надходження
над швидкістю обробки найстаріший кадр відкидається, лічильник
``backpressure_dropped_frames_total`` зростає, споживання пам’яті лишається
обмеженим глибиною черги.

| Показник | Значення |
|----------|---------:|
| Produced frames | 645 |
| Consumed frames | 331 |
| Dropped frames | 123 |
| Drop rate | 19.07% |
| Latency p50 | 5123.58 ms |
| Latency p95 | 6191.37 ms |
| Latency mean | 4314.24 ms |
| Queue maxsize | 200 |

![](../docs/figures/backpressure_queue.png)

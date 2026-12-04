<p align="center">
  <img width="200" src="/gpgpu_logo.png" alt="GPGPU course logo">
</p>

В этом репозитории предложены задания для [курса по вычислениям на видеокартах в CS Space](https://csspace.io/course/2026fall-gpu)

Задания:

- [Задание 0](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task00): ```[до 21.09, 5 баллов]``` Вводное.
- [Задание 1](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task01): ```[до 28.09, 5 баллов]``` A+B сложение матриц (задание на *coalesced memory access*).
- [Задание 2](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task02): ```[до 05.10, 4+6 баллов]``` Теоретическое задание ```4 балла``` + практическое задание ```6 баллов```: фрактал Мандельброта, сумма чисел.
- [Задание 3](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task03): ```[до 12.10, 10 баллов]``` Транспонирование матрицы. Умножение матриц. Дополнительные баллы ```престижа``` за Tensor Cores (CUDA, WMMA) или cooperative matrix (расширение Vulkan).
- [Задание 4](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task04): ```[до 19.10, 10 баллов]``` Префиксные суммы. Дополнительные 5 баллов ```престижа``` за 70+ GB/s.
- [Задание 5](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task05): ```[до 26.10, 10 баллов]``` Radix sort (поразрядная сортировка). Ценник баллов ```престижа```: 5 за 600+ КК/s, 1 за 300+ KK/s.
- [Задание 6](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task06): ```[до 02.11, 10 баллов]``` Merge sort (сортировка слиянием). ```Престиж```: 5/3/2/1 баллов за 1500/1200/900/600+ KK/s соответственно.
- [Задание 7](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task07): ```[до 09.11, 5 баллов]``` SpMV (умножение разреженной CSR-матрицы на вектор).
- [Задание 8](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task08): ```[до 16.11+23.11, 5+10 баллов]``` Ray Tracing: обход BVH ```5 баллов``` + построение LBVH на GPU ```10 баллов```. ```Престиж```: 5 баллов за denoising, 10 баллов за RT cores hardware acceleration.
- [Задание 9](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task09): ```[до 30.11, 7 баллов]``` Чистое математическое SDF искусство.
- [Задание 10](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/task10): ```[до 07.12, 10 баллов]``` Ускорение software GPGPU rasterization на основании идей [cudaraster](https://research.nvidia.com/sites/default/files/pubs/2011-08_High-Performance-Software-Rasterization/laine2011hpg_paper.pdf).

Другое:

- [Аннотация курса](https://csspace.io/course/2026fall-gpu)
- [Записи лекций](https://www.youtube.com/watch?v=H0NVZ8k3wno&list=PLBD2NlYIwZ2d9Vii8OEKOJqdm74zOXZEY)
- [Таблица лучших решений](https://github.com/GPGPUCourse/GPGPUTasks2026/blob/main/LEADERBOARD.md)
- [Слайды](https://github.com/GPGPUCourse/GPGPUTasks2026/tree/main/slides)
- [Билеты к экзамену](https://github.com/GPGPUCourse/GPGPUTasks2026/blob/main/%D0%AD%D0%BA%D0%B7%D0%B0%D0%BC%D0%B5%D0%BD%20%D0%BF%D0%BE%20GPGPU%202026%2C%20CS%20Space.pdf)

<p align="center">
  <img width="400" src="/gpgpu_streaming_multiprocessor.jpg" alt="Streaming Multiprocessor">
</p>

# ML6. Unsupervised Learning. Dimensionality Reduction

Проект посвящён методам снижения размерности: matrix factorization (SVD, PCA, NMF) и manifold learning (t-SNE, UMAP, LLE), а также их практическому применению.

## Датасеты

- [Book Recommendation Dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset) — `Users.csv`, `Ratings.csv`
- [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)
- [Background Models Challenge](http://backgroundmodelschallenge.eu/) — `Video_008.avi`
- Face Expression Recognition Dataset (happy/sad) — для бонусной части
- Набор grayscale-изображений — для сжатия через SVD

## Задания

### 1. Теоретические вопросы
- Для каких из изученных моделей актуально проклятие размерности и почему
- Разница между PCA и SVD
- Разница между NMF и SVD
- Структура алгоритма Locally Linear Embedding

### 2. Классификация на разреженных признаках
- Загрузить Book Recommendation Dataset, построить разреженную матрицу user-book
- Разбить данные на train/valid/test
- Обучить линейную модель и random forest для предсказания возраста пользователя по его взаимодействиям с книгами
- Сжать признаки с помощью PCA и UMAP
- Обучить модели на сжатых признаках, сравнить время обучения и качество

### 3. Визуализации
- Загрузить MNIST, представить изображения цифр в виде векторов
- Снизить размерность до 2D с помощью PCA, SVD, Randomized-SVD, t-SNE, UMAP и LLE
- Предложить метрики и сравнить методы по качеству разделения классов цифр

### 4. Сжатие изображений через SVD
- Выбрать 3 случайных grayscale-изображения
- Разложить матрицу через SVD, получить low-rank аппроксимации для разных рангов
- Построить график распределения explained variance от ранга

### 5. Выделение фона видео через SVD
- Загрузить видео из Background Models Challenge, представить его как матрицу кадров
- Разложить через SVD и восстановить фон через low-rank аппроксимацию

### Bonus. Морфинг эмоций на лицах
- Сжать датасет лиц (happy/sad) через PCA
- Вычислить "вектор эмоции" как разность средних PCA-векторов классов
- Провести морфинг лица вдоль этого вектора

## Что было сделано

### src/ml6.ipynb

**Работа с данными:**
- `load_idx_images` / `load_idx_label` — парсинг бинарного формата IDX (MNIST)
- `img_to_grayscale` — конвертация RGB в grayscale (ITU-R BT.601)
- `load_face_images` — загрузка и нормализация изображений лиц

**SVD и реконструкция:**
- `reconstruct` — восстановление матрицы по усечённому SVD-разложению (`U_k Σ_k V_k^T`)
- `plot_svd_reconstructions` — визуализация реконструкций изображения при разных рангах
- `plot_explained_variance` — кумулятивная explained variance по сингулярным значениям

**PCA и морфинг лиц:**
- `reconstruct_from_pca` — восстановление изображения лица из PCA-представления
- `plot_emotion_transform` — сдвиг лица в PCA-пространстве вдоль вектора эмоции с визуализацией серии реконструкций

**Основные шаги в ноутбуке:**
- Book Recommendation Dataset: построение разреженной user-item матрицы, сравнение LinearRegression/RandomForestRegressor на сырых признаках, после TruncatedSVD и после UMAP (RMSE, R², время обучения)
- MNIST: сравнение 2D-эмбеддингов PCA, TruncatedSVD (arpack/randomized), t-SNE, UMAP, LLE с оценкой качества через Davies-Bouldin score
- Сжатие изображений через ручной `np.linalg.svd`, реконструкция при разных k, визуализация explained variance
- Background subtraction: чтение видео через OpenCV, SVD на матрице кадров, восстановление фона low-rank аппроксимацией (k=5)
- Bonus: PCA-сжатие лиц, вычисление вектора эмоции happy↔sad, морфинг с визуализацией при разных alpha

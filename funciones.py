import os, re, string, requests
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from pyspark.sql import SparkSession
from pyspark.ml.feature import CountVectorizer, IDF
from pyspark.sql.functions import udf, col
from pyspark.sql.types import ArrayType, StringType, FloatType

nltk.download('stopwords', quiet=True)
sw = stopwords.words('english')
punct = set(string.punctuation)

def descargar(n):
    os.makedirs('libros', exist_ok=True)
    soup = BeautifulSoup(requests.get('https://www.gutenberg.org/browse/scores/top').text, 'html.parser')
    links = soup.find_all('ol')[4].find_all('a')[:n]
    resultado = []
    for a in links:
        m = re.search(r'/ebooks/(\d+)', a['href'])
        if not m:
            continue
        bid = m.group(1)
        #probamo el formato nuevo, si no jala uso el viejo
        r = requests.get('https://www.gutenberg.org/ebooks/' + bid + '.txt.utf-8')
        if r.status_code != 200:
            r = requests.get('https://www.gutenberg.org/files/' + bid + '/' + bid + '-0.txt')
        if r.status_code == 200:
            open('libros/' + bid + '.txt', 'w', encoding='utf-8').write(r.text)
            resultado.append((bid, a.text.strip()))
    return resultado

def limpiar(texto):
    # quitamos puntuacion, pasasmo a minusculas y filtro stopwords
    texto = ''.join(c for c in texto if c not in punct).lower()
    return [p for p in texto.split() if p not in sw and len(p) > 2]


def calcular():
    spark = SparkSession.builder.master('local[*]').appName('tfidf').getOrCreate()

    datos = []
    for f in os.listdir('libros'):
        if f.endswith('.txt'):
            texto = open('libros/' + f, encoding='utf-8', errors='ignore').read()
            datos.append((f.replace('.txt', ''), texto))

    df = spark.createDataFrame(datos, ['id', 'texto'])
    df = df.withColumn('palabras', udf(limpiar, ArrayType(StringType()))(col('texto')))

    # vectorizar y calcular tf-idf
    cv = CountVectorizer(inputCol='palabras', outputCol='tf', vocabSize=20000).fit(df)
    df = cv.transform(df)
    df = IDF(inputCol='tf', outputCol='tfidf').fit(df).transform(df)

    # guardamos vectores y vocabulario en disco
    os.makedirs('vectores', exist_ok=True)
    df.select('id', 'tfidf').write.mode('overwrite').parquet('vectores/tfidf.parquet')
    open('vectores/vocab.txt', 'w').write('\n'.join(cv.vocabulary))

    # matriz de similitud
    def cos(v1, v2):
        return float(v1.dot(v2) / (v1.norm(2) * v2.norm(2) + 1e-10))

    cos_udf = udf(cos, FloatType())
    a = df.select(col('id').alias('id_a'), col('tfidf').alias('vec_a'))
    b = df.select(col('id').alias('id_b'), col('tfidf').alias('vec_b'))
    pares = a.crossJoin(b).withColumn('sim', cos_udf('vec_a', 'vec_b'))

    os.makedirs('similitud', exist_ok=True)
    pares.write.mode('overwrite').parquet('similitud/pares.parquet')

    spark.stop()


def palabras(libro, k):
    spark = SparkSession.builder.master('local[*]').appName('p').getOrCreate()
    df = spark.read.parquet('vectores/tfidf.parquet')
    vec = df.filter(df.id == libro).collect()[0]['tfidf'].toArray()
    spark.stop()
    vocab = open('vectores/vocab.txt').read().split('\n')
    top = vec.argsort()[::-1][:k]
    return [(vocab[i], vec[i]) for i in top if vec[i] > 0]


def recomendar(libro, k):
    spark = SparkSession.builder.master('local[*]').appName('r').getOrCreate()
    df = spark.read.parquet('similitud/pares.parquet')
    top = (df.filter((df.id_a == libro) & (df.id_b != libro))
             .orderBy(df.sim.desc())
             .limit(k)
             .collect())
    spark.stop()
    return [(r['id_b'], r['sim']) for r in top]

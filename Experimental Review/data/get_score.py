import pandas as pd
from snownlp import SnowNLP
path = 'data_mi_已获得最新时间评论.csv'
data = pd.read_csv(path)

comment = data['评论']
emo = []
for text in range(len(comment)):
    s = SnowNLP(comment[text])
    sentiment = s.sentiments
    emo.append(round(sentiment,2))
data['emo'] = emo
print(data)
data.to_csv('data_mi_已获得最新时间评论_emo.csv')
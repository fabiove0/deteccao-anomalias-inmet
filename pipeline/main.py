from extract import extract
from transform import transform
from feature_engineering import create_features
from load import load

df = extract("/home/fabio/tcc/deteccao-anomalias-inmet/dados")

df = transform(df)

#df = create_features(df)

#load(df)

print("Pipeline concluído.")
# Databricks notebook source
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans

assembler = VectorAssembler(
    inputCols=["Quantity","Price"], 
        outputCol="features")

        data = assembler.transform(df)

        kmeans = KMeans(k=3, seed=1)
        model = kmeans.fit(data)

        predictions = model.transform(data)
        predictions.select("Product","prediction").show(10)
        
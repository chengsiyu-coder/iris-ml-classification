# 鸢尾花分类 - 机器学习项目

这是一个基于经典鸢尾花数据集的机器学习分类项目，使用 Python 和 scikit-learn 实现。

## 项目简介

本项目实现了对鸢尾花（Iris）数据集的分类任务，使用了多种机器学习算法：
- 随机森林（Random Forest）
- 支持向量机（SVM）
- 逻辑回归（Logistic Regression）

## 功能特性

- 数据加载与探索性分析
- 数据预处理（标准化、划分训练集/测试集）
- 多种模型训练与比较
- 交叉验证评估
- 超参数调优（GridSearchCV）
- 结果可视化
- 新样本预测

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

```bash
python iris_classification.py
```

## 项目结构

```
ml_project/
├── iris_classification.py  # 主程序
├── requirements.txt        # 依赖包
└── README.md              # 项目说明
```

## 算法说明

### 1. 随机森林（Random Forest）
- 集成学习方法
- 使用多棵决策树进行投票
- 特征重要性分析

### 2. 支持向量机（SVM）
- 核函数：RBF
- 适用于高维数据分类

### 3. 逻辑回归（Logistic Regression）
- 线性分类器
- 可解释性强

## 评估指标

- 准确率（Accuracy）
- 交叉验证分数
- 混淆矩阵
- 分类报告（精确率、召回率、F1分数）

## 数据集

使用 sklearn 内置的鸢尾花数据集，包含：
- 150 个样本
- 4 个特征：花萼长度、花萼宽度、花瓣长度、花瓣宽度
- 3 个类别：Setosa、Versicolor、Virginica

## 作者

机器学习入门项目

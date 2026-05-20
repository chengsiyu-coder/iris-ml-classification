import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class IrisClassifier:
    def __init__(self):
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}

    def load_data(self):
        iris = load_iris()
        self.data = pd.DataFrame(data=np.c_[iris['data'], iris['target']],
                                 columns=iris['feature_names'] + ['target'])
        self.X = self.data.drop('target', axis=1)
        self.y = self.data['target']
        print("数据集加载成功！")
        print(f"数据集形状: {self.X.shape}")
        print(f"\n前5行数据:")
        print(self.data.head())
        return self

    def explore_data(self):
        print("\n" + "="*50)
        print("数据探索分析")
        print("="*50)
        print(f"\n数据统计信息:")
        print(self.data.describe())
        print(f"\n目标变量分布:")
        print(self.data['target'].value_counts())
        return self

    def preprocess_data(self, test_size=0.2, random_state=42):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        print(f"\n数据预处理完成:")
        print(f"训练集大小: {self.X_train.shape}")
        print(f"测试集大小: {self.X_test.shape}")
        return self

    def train_models(self):
        print("\n" + "="*50)
        print("模型训练")
        print("="*50)

        # 随机森林
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(self.X_train_scaled, self.y_train)
        self.models['Random Forest'] = rf

        # 支持向量机
        svm = SVC(kernel='rbf', random_state=42)
        svm.fit(self.X_train_scaled, self.y_train)
        self.models['SVM'] = svm

        # 逻辑回归
        lr = LogisticRegression(random_state=42, max_iter=200)
        lr.fit(self.X_train_scaled, self.y_train)
        self.models['Logistic Regression'] = lr

        print("所有模型训练完成！")
        return self

    def evaluate_models(self):
        print("\n" + "="*50)
        print("模型评估")
        print("="*50)

        for name, model in self.models.items():
            y_pred = model.predict(self.X_test_scaled)
            accuracy = accuracy_score(self.y_test, y_pred)
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5)

            self.results[name] = {
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred
            }

            print(f"\n{name}:")
            print(f"  测试集准确率: {accuracy:.4f}")
            print(f"  交叉验证准确率: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"  分类报告:")
            print(classification_report(self.y_test, y_pred, target_names=['Setosa', 'Versicolor', 'Virginica']))

        return self

    def hyperparameter_tuning(self):
        print("\n" + "="*50)
        print("超参数调优 - 随机森林")
        print("="*50)

        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, None],
            'min_samples_split': [2, 5, 10]
        }

        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )

        grid_search.fit(self.X_train_scaled, self.y_train)

        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳交叉验证分数: {grid_search.best_score_:.4f}")

        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(self.X_test_scaled)
        print(f"调优后测试集准确率: {accuracy_score(self.y_test, y_pred):.4f}")

        return self

    def plot_results(self):
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 特征重要性 (随机森林)
        rf_model = self.models['Random Forest']
        feature_importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)

        axes[0, 0].bar(feature_importance['feature'], feature_importance['importance'])
        axes[0, 0].set_title('Feature Importance (Random Forest)')
        axes[0, 0].set_xlabel('Features')
        axes[0, 0].set_ylabel('Importance')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # 2. 模型准确率对比
        model_names = list(self.results.keys())
        accuracies = [self.results[name]['accuracy'] for name in model_names]

        axes[0, 1].bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'salmon'])
        axes[0, 1].set_title('Model Accuracy Comparison')
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_ylim(0, 1)
        for i, v in enumerate(accuracies):
            axes[0, 1].text(i, v + 0.01, f'{v:.4f}', ha='center')

        # 3. 混淆矩阵
        y_pred = self.models['Random Forest'].predict(self.X_test_scaled)
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Setosa', 'Versicolor', 'Virginica'],
                    yticklabels=['Setosa', 'Versicolor', 'Virginica'],
                    ax=axes[1, 0])
        axes[1, 0].set_title('Confusion Matrix (Random Forest)')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')

        # 4. 特征分布
        self.data.boxplot(column=self.X.columns.tolist(), ax=axes[1, 1])
        axes[1, 1].set_title('Feature Distribution')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig('results.png', dpi=300, bbox_inches='tight')
        print("\n可视化结果已保存到 results.png")
        plt.show()

        return self

    def predict_sample(self, sample):
        sample_scaled = self.scaler.transform([sample])
        prediction = self.models['Random Forest'].predict(sample_scaled)[0]
        probabilities = self.models['Random Forest'].predict_proba(sample_scaled)[0]

        classes = ['Setosa', 'Versicolor', 'Virginica']
        print(f"\n预测结果: {classes[prediction]}")
        print("预测概率:")
        for i, prob in enumerate(probabilities):
            print(f"  {classes[i]}: {prob:.4f}")

        return classes[prediction], probabilities


def main():
    print("="*50)
    print("鸢尾花分类 - 机器学习项目")
    print("="*50)

    # 创建分类器实例
    classifier = IrisClassifier()

    # 执行完整的机器学习流程
    (classifier
     .load_data()
     .explore_data()
     .preprocess_data()
     .train_models()
     .evaluate_models()
     .hyperparameter_tuning()
     .plot_results())

    # 示例预测
    print("\n" + "="*50)
    print("示例预测")
    print("="*50)
    sample = [5.1, 3.5, 1.4, 0.2]
    print(f"输入样本: {sample}")
    classifier.predict_sample(sample)

    print("\n" + "="*50)
    print("项目完成！")
    print("="*50)


if __name__ == "__main__":
    main()

## Evaluating Model Performance

Quantifying the predictive performance of machine learning models is an important part of the model building cycle. Its implementation in the DynaML framework is utilized in two key contexts.

* Model Validation: Understanding how well a model performed.
* Model Comparison: When using kernel based models it is imperetive to compare various model instances that arise from usage of kernels with varying hyper-parameters.

Model evaluation classes in DynaML all extend the abstract `Metrics[P]` trait. Here the type parameter `P` denotes the type of the predicticed values. In most cases it is Double (which is the case for all models which predict a scalar value). This trait can be subclassed to create custom evaluation classes for more complex models. The two most common evaluation classes are shown below.

* The `RegressionMetrics` class
* The `BinaryClassificationMetrics` class

Both classes take as input two parameters, `scoresAndLabels: List[(Double, Double)]`; a list of predicted target values and actual observed targets, and `len: Int` the number of test observations. The `RegressionMetrics` class calculates _RMSE_, _MAE_,_RMSLE_ and _R<sup>2</sup>_, while the `BinaryClassificationMetrics` class calculates the classification accuracy, area under the _PR_ and _ROC_ curves. A summary of the model performance can be printed on the console by the `.print()` method of the classes, while the `.generatePlots()` produces charts relating to the model performance such as the _ROC_ and _PR_ curves in `BinaryClassificationMetrics`, while in `RegressionMetrics` it renders the residual scatter plots/histograms and goodness of fit charts.

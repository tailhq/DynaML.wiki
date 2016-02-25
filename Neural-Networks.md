[[images/neural-network.png]]



## Feed forward neural nets
Neural networks are powerful function approximation algorithms. For a detailed introduction on Neural Networks and their many intricacies consider refering to Simon Haykin's [book](http://www.amazon.com/Neural-Networks-A-Comprehensive-Foundation/dp/B000O8QMAU). DynaML currently supports feed forward neural nets and neural committee models.

## Constructing a Feed Forward Neural Net

To create a feedforward network we need three entities.

* The training data (type parameter `D`)
* A data pipe which transforms the original data into a data structure that understood by the `FeedForwardNetwork`
* The network architecture (i.e. the network as a graph object)


A standard feedforward network can be created by first initializing the network architecture/graph.

```scala
val gr = FFNeuralGraph(num_inputs = 3, num_outputs = 1, 
hidden_layers = 1, List("logsig", "linear"), List(5))
```

This creates a neural network graph with one hidden layer, 3 input nodes, 1 output node and assigns sigmoid activation in the hidden layer. It also creates 5 neurons in the hidden layer.

Next we create a data transform pipe which converts instances of the data input-output patterns to `(DenseVector[Double], DenseVector[Double])`, this is required in many data processing applications where the data structure storing the training data is not a [breeze](https://github.com/scalanlp/breeze) vector.

Lets say we have data in the form `trainingdata: Stream[(DenseVector[Double], Double)]`, i.e. we have input features as breeze vectors and scalar output values which help the network learn an unknown function. We can write the transform as.

```scala
val transform = DataPipe((d: Stream[(DenseVector[Double], Double)]) =>
d.map(el => (el._1, DenseVector(el._2))))
```

We are now in a position to initialize a feed forward neural network model.

```scala
val model = new FeedForwardNetwork[Stream[(DenseVector[Double], Double)]](trainingdata, gr, transform)
```

Here the variable `trainingdata` represents the training input output pairs, which must conform to the type argument given in square brackets (i.e. `Stream[(DenseVector[Double], Double)]`).

Training the model using back propagation can be done as follows, you can set custom values for the backpropagation parameters like the learning rate, momentum factor, mini batch fraction, regularization and number of learning iterations.

```scala
model.setLearningRate(0.09)
   .setMaxIterations(100)
   .setBatchFraction(0.85)
   .setMomentum(0.45)
   .setRegParam(0.0001)
   .learn()
```

The trained model can now be used for prediction, by using either the `predict()` method or the `feedForward()` value member both of which are members of `FeedForwardNetwork` (refer to the [api](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.neuralnets.FeedForwardNetwork) docs for more details).

```scala
val pattern = DenseVector(2.0, 3.5, 2.5)
val prediction = model.predict(pattern)
```



## Useful Links

### DynaML API docs
* [Feedforward Networks](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.neuralnets.FeedForwardNetwork)
* [Neural Networks base class](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.neuralnets.NeuralNetwork)

### DynaML Examples
#### Neural Networks Delve ([api doc](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.examples.TestNNDelve$))

```scala
TestNNDelve(1, List(5), List("logsig", "linear"),
 stepSize = 0.01, maxIt = 200, mini = 1.0,
 alpha = 0.35, training = 150,
 regularization = 0.0001)
```
#### Neural Networks Boston Housing ([api doc](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.examples.TestNNHousing$))

```scala
TestNNHousing(1, List(25), List("logsig", "linear"),
 trainFraction = 0.85, stepSize = 0.001, maxIt = 20,
 mini = 1.0, alpha = 0.5, regularization = 2.0)
```

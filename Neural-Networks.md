[[images/neural-network.png]]



## Feed forward neural nets
Neural networks are powerful function approximation algorithms. For a detailed introduction on Neural Networks and their many intricacies consider refering to Simon Haykin's [book](http://www.amazon.com/Neural-Networks-A-Comprehensive-Foundation/dp/B000O8QMAU). DynaML currently supports feed forward neural nets and neural committee models.

## Implementing a Neural Net

Neural nets are parametric models hence in DynaML they are implemented as child traits to `ParameterizedLearner`. To create your own neural network, you have to extend the base trait `NeuralNetwork`, the parameters of the neural net implementation must extend the `NeuralGraph` trait

```scala

import breeze.linalg.{DenseVector, DenseMatrix}
import io.github.mandar2812.dynaml.models.ParameterizedLearner

/**
  *
  * Top level trait defining
  * properties of a neural network.
  *
  * @tparam G The type of the data structure containing the
  *           training data set.
  *
  * @tparam P The underlying base graph from which the [[NeuralGraph]]
  *           object is constructed.
  *
  * @tparam T A subclass of the [[NeuralGraph]] object with [[P]] as the
  *           base graph
  *
  * @tparam Pattern The type of an individual data pattern
  * */
trait NeuralNetwork[G, P, T <: NeuralGraph[P], Pattern] extends
ParameterizedLearner[G, Int, T,
  DenseVector[Double], DenseVector[Double],
  Stream[Pattern]] {

  val inputDimensions: Int

  val outputDimensions: Int

  val hiddenLayers: Int

  val activations: List[(Double) => Double]

  val neuronCounts: List[Int]

  /**
    * Convert the data structure from type [[G]]
    * to a [[Stream]] of [[Pattern]] objects
    *
    * */
  def dataAsStream(d: G): Stream[Pattern]
}
```

```scala
/**
  * A Neural Graph is an encapsulation
  * of a base graph of type [[B]] with
  * a set of predifined behaviors.
  *
  * @tparam B The type of the encapsulated
  *           base graph object
  */
trait NeuralGraph[B] {
  protected val g: B
  val num_inputs: Int
  val num_outputs: Int
  val forwardPass: (DenseVector[Double]) => DenseVector[Double]
}
```


## Useful Links

### DynaML API docs
* [Feedforward Networks](https://transcendent-ai-labs.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.neuralnets.FeedForwardNetwork)
* [Neural Networks base trait](https://transcendent-ai-labs.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.neuralnets.NeuralNetwork)

### DynaML Examples
#### Neural Networks Delve ([api doc](https://transcendent-ai-labs.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.examples.TestNNDelve$))

```scala
TestNNDelve(1, List(5), List("logsig", "linear"),
 stepSize = 0.01, maxIt = 200, mini = 1.0,
 alpha = 0.35, training = 150,
 regularization = 0.0001)
```
#### Neural Networks Boston Housing ([api doc](https://transcendent-ai-labs.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.examples.TestNNHousing$))

```scala
TestNNHousing(1, List(25), List("logsig", "linear"),
 trainFraction = 0.85, stepSize = 0.001, maxIt = 20,
 mini = 1.0, alpha = 0.5, regularization = 2.0)
```
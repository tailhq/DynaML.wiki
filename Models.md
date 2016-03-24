All models in DynaML are sub-classes/traits of the `Model[T,Q,R]` trait.

```scala

/**
  * Basic Higher Level abstraction
  * for Machine Learning models.
  *
  * @tparam T The type of the training & test data
  *
  * @tparam Q The type of a single input pattern
  *
  * @tparam R The type of a single output pattern
  *
  * */
trait Model[T, Q, R] {

  /**
    * The training data
    * */
  protected val g: T

  /**
    * Predict the value of the
    * target variable given a
    * point.
    *
    * */
  def predict(point: Q): R
}

```

This top level trait is then extended to represent some common model categories.

## Parameterized Models

```scala

/**
 * Skeleton of Parameterized Model
 * @tparam G The type of the underlying data.
 * @tparam K The type of indexing on the feature vectors.
 * @tparam T The type of the parameters
 * @tparam Q A Vector/Matrix representing the features of a point
 * @tparam R The type of the output of the predictive model
 *           i.e. A Real Number or a Vector of outputs.
 * @tparam S The type of the edge containing the
 *           features and label.
 *
 * */
trait ParameterizedLearner[G, K, T, Q <: Tensor[K, Double], R, S]
  extends Model[G, Q, R] {
  protected var params: T
  protected val optimizer: RegularizedOptimizer[K, T, Q, R, S]
  /**
   * Learn the parameters
   * of the model which
   * are in a node of the
   * graph.
   *
   * */
  def learn(): Unit

  /**
   * Get the value of the parameters
   * of the model.
   * */
  def parameters() = this.params

  def updateParameters(param: T): Unit = {
    this.params = param
  }

  def setMaxIterations(i: Int): this.type = {
    this.optimizer.setNumIterations(i)
    this
  }

  def setBatchFraction(f: Double): this.type = {
    assert(f >= 0.0 && f <= 1.0, 
           "Mini-Batch Fraction should be between 0.0 and 1.0")
    this.optimizer.setMiniBatchFraction(f)
    this
  }

  def setLearningRate(alpha: Double): this.type = {
    this.optimizer.setStepSize(alpha)
    this
  }

  def setRegParam(r: Double): this.type = {
    this.optimizer.setRegParam(r)
    this
  }

  def initParams(): T

}

```

This trait gives an abstract form to parametric machine learning models, it can be readily extended to implement all learning models where the objective is to infer the values of these parameters given the data. Thus this model class also requires specifying an optimization primitive as a member object.


##Linear Models

```scala

/**
 * Represents skeleton of a
 * Linear Model.
 *
 * @tparam T The underlying type of the data structure
 *           ex. Gremlin, Neo4j, Spark RDD etc
 * @tparam K1 The type of indexing in the parameters
 * @tparam K2 The type of indexing in the feature space.
 * @tparam P A Vector/Matrix of Doubles indexed using [[K1]]
 * @tparam Q A Vector/Matrix representing the features of a point
 * @tparam R The type of the output of the predictive model
 *           i.e. A Real Number or a Vector of outputs.
 * @tparam S The type of the data containing the
 *           features and label.
 * */

trait LinearModel[T, K1, K2,
  P <: Tensor[K1, Double], Q <: Tensor[K2, Double], R, S]
  extends ParameterizedLearner[T, K2, P, Q, R, S] {

  /**
    * The non linear feature mapping implicitly
    * defined by the kernel applied, this is initialized
    * to an identity map.
    * */
  var featureMap: (Q) => Q = identity



  def clearParameters(): Unit

}
```

This interface represents the _Generalized Linear Model_ (GLM) category of learners.

[[http://mathurl.com/hqlkj9t.png]]

The input features are mapped via a non-linear set of basis functions which serve as operative features for a linear in the parameters model.
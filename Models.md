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

This top level trait is then extended to represent some common model classes.
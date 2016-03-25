Optimization routines form the core of any machine learning framework, in DynaML they can be seen in two distinct roles, model solvers and model selection routines. All optimization routines in DynaML extend two top level traits.

- ```Optimizer[K, P, Q, R, S]```: This base trait defines the skeleton of subroutines which learn parameters/coefficients of models. 

```scala

/**
 * Trait for optimization problem solvers.
 *
 * @tparam K The type indexing the Parameter vector, should be Int in
 *           most cases.
 * @tparam P The type of the parameters of the model to be optimized.
 * @tparam Q The type of the predictor variable
 * @tparam R The type of the target variable
 * @tparam S The type of the edge containing the
 *           features and label.
 */
trait Optimizer[K, P, Q, R, S] extends Serializable {

  /**
   * Solve the convex optimization problem.
   */
  def optimize(nPoints: Long, ParamOutEdges: S, initialP: P): P
}
```

- ```GlobalOptimizer[T <: GloballyOptimizable]```: This trait defines the abstract form of optimizers which search in the space of hyper-parameters i.e. solve the model selection problem.

```scala

/**
 * 
 *
 * High level interface defining the
 * core functions of a global optimizer
 */
trait GlobalOptimizer[T <: GloballyOptimizable] {

  val system: T

  def optimize(initialConfig: Map[String, Double],
               options: Map[String, String] = Map())
			   : (T, Map[String, Double])

}
```

When implementing global optimization routines for models in DynaML it is important to note that the model classes must extend the `GloballyOptimizable` trait and implement its functions.

```scala
/**
 * We define a common binding
 * characteristic between all "globally optimizable"
 * models i.e. models where hyper-parameters can
 * be optimized/tuned.
 */
trait GloballyOptimizable {

  /**
   * Stores the names of the hyper-parameters
   * */
  protected var hyper_parameters: List[String]

  /**
   * A Map which stores the current state of
   * the system.
   * */
  protected var current_state: Map[String, Double]

  /**
   * Calculates the energy of the configuration,
   * in most global optimization algorithms
   * we aim to find an approximate value of
   * the hyper-parameters such that this function
   * is minimized.
   *
   * @param h The value of the hyper-parameters in the configuration space
   * @param options Optional parameters about configuration
   * @return Configuration Energy E(h)
   * */
  def energy(h: Map[String, Double],
             options: Map[String, String] = Map()): Double

  /**
    * Calculates the gradient energy of the configuration and
    * subtracts this from the current value of h to yield a new
    * hyper-parameter configuration.
    *
    * Over ride this function if you aim to implement a gradient based
    * hyper-parameter optimization routine like ML-II
    *
    * @param h The value of the hyper-parameters in the configuration space
    * @return Gradient of the objective function as a Map
    * */
  def gradEnergy(h: Map[String, Double])
  : Map[String, Double] = Map()

}
```

## Useful Links

### User Guide

* [Optimization Primitives](http://mandar2812.github.io/DynaML/optimization-primitives/)
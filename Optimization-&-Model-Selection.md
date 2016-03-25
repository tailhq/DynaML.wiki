Optimization routines form the core of any machine learning framework, in DynaML they can be seen in two distinct roles, model solvers and model selection routines. All optimization routines in DynaML extend two top level traits.

- ```Optimizer[K, P, Q, R, S]```:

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

- ```GlobalOptimizer[T <: GloballyOptimizable]```:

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

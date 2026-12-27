package sk.ainet.lang.nn.transformer

import sk.ainet.lang.nn.Module
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType

/**
 * What a decoder layer carries from one forward call to the next: a [KVCache] for attention, a
 * [RecurrentState] for a recurrent layer. A runtime finds every state by walking the module tree
 * and treats them alike.
 */
public interface LayerState {
    /** Forget everything, as at the start of a new sequence. */
    public fun reset()

    /**
     * An independent copy of the state, taken between two forward calls. Later calls do not
     * change it, and it can be restored any number of times.
     *
     * @throws UnsupportedOperationException when this kind of state cannot be copied
     */
    public fun snapshot(): LayerStateSnapshot

    /**
     * Continue from [snapshot], which came from this state or from one of the same kind and shape.
     *
     * @throws IllegalArgumentException when the snapshot does not fit
     */
    public fun restore(snapshot: LayerStateSnapshot)
}

/** A saved [LayerState]. Its content belongs to the kind of state that made it. */
public interface LayerStateSnapshot

/**
 * The state of a recurrent (linear attention) layer. Its size does not depend on the context length.
 *
 * - [convHistory]: the last `convSteps` inputs of the causal convolution, `[convSteps, convChannels]`,
 *   oldest first.
 * - [memory]: one `[keyDim, valueDim]` matrix per head.
 *
 * The arrays live on the heap and are owned by this object. A layer copies values into them and
 * never keeps a tensor of the step here: a forward scope recycles that storage on the next call.
 */
public class RecurrentState<T : DType, V>(
    public val convSteps: Int,
    public val convChannels: Int,
    public val heads: Int,
    public val keyDim: Int,
    public val valueDim: Int,
    override val name: String = "RecurrentState",
) : Module<T, V>(), LayerState {

    init {
        require(convSteps >= 0 && convChannels > 0 && heads > 0 && keyDim > 0 && valueDim > 0) {
            "$name: invalid sizes convSteps=$convSteps convChannels=$convChannels heads=$heads keyDim=$keyDim valueDim=$valueDim"
        }
    }

    public val convHistory: FloatArray = FloatArray(convSteps * convChannels)
    public val memory: FloatArray = FloatArray(heads * keyDim * valueDim)

    override val modules: List<Module<T, V>> = emptyList()

    /** Not part of the data flow; present so the state is found in the module tree, like [KVCache]. */
    override fun onForward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> = input

    override fun reset() {
        convHistory.fill(0f)
        memory.fill(0f)
    }

    override fun snapshot(): LayerStateSnapshot = Snapshot(convHistory.copyOf(), memory.copyOf(), shape())

    override fun restore(snapshot: LayerStateSnapshot) {
        require(snapshot is Snapshot && snapshot.shape == shape()) { "$name: the snapshot is not from a recurrent state of the same shape" }
        snapshot.convHistory.copyInto(convHistory)
        snapshot.memory.copyInto(memory)
    }

    private fun shape(): List<Int> = listOf(convSteps, convChannels, heads, keyDim, valueDim)

    private class Snapshot(val convHistory: FloatArray, val memory: FloatArray, val shape: List<Int>) : LayerStateSnapshot
}

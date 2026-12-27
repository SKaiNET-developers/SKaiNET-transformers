package sk.ainet.lang.nn.dsl.decoder

import sk.ainet.lang.memory.DirectBufferStorage
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.BufferPackedTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.storage.TensorEncoding
import java.io.IOException
import java.nio.channels.FileChannel
import java.nio.file.Path

internal actual fun openTensorFile(path: String): TensorFile? = try {
    MappedTensorFile(FileChannel.open(Path.of(path)))
} catch (_: IOException) {
    null
}

private class MappedTensorFile(private val channel: FileChannel) : TensorFile {
    override fun map(offset: Long, bytes: Long, shape: Shape, encoding: TensorEncoding): TensorData<*, *> =
        BufferPackedTensorData(shape, DirectBufferStorage.borrow(channel.map(FileChannel.MapMode.READ_ONLY, offset, bytes)), encoding)

    override fun close() = channel.close()
}

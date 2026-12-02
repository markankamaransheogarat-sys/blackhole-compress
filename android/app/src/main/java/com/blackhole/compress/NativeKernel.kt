package com.blackhole.compress

object NativeKernel {
    val isLoaded: Boolean = try {
        System.loadLibrary("bh_native")
        init()
        true
    } catch (_: Throwable) {
        false
    }

    @JvmStatic
    external fun init()

    @JvmStatic
    external fun cmixCompress(input: ByteArray): ByteArray?

    @JvmStatic
    external fun cmixDecompress(payload: ByteArray, outLen: Int): ByteArray?

    @JvmStatic
    external fun prankForward(input: ByteArray): ByteArray?

    @JvmStatic
    external fun prankInverse(payload: ByteArray): ByteArray?
}

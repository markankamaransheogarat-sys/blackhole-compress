#include <jni.h>
#include <stdint.h>
#include <stdlib.h>

void bh_init(void);
int bh_cmix_compress(const uint8_t *in, size_t in_len, uint8_t **out, size_t *out_len);
int bh_cmix_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len);
int bh_prank_forward(
    const uint8_t *in, size_t in_len,
    uint8_t **out, size_t *out_len,
    uint32_t *top1_hits_out, uint32_t *top3_hits_out
);
int bh_prank_inverse(const uint8_t *in, size_t in_len, uint8_t **out, size_t *out_len);
void bh_free(void *ptr);

JNIEXPORT void JNICALL
Java_com_blackhole_compress_NativeKernel_init(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    bh_init();
}

JNIEXPORT jbyteArray JNICALL
Java_com_blackhole_compress_NativeKernel_cmixCompress(JNIEnv *env, jclass clazz, jbyteArray input) {
    (void)clazz;
    if (!input) return NULL;
    jsize len = (*env)->GetArrayLength(env, input);
    if (len < 0) return NULL;
    if (len == 0) {
        return (*env)->NewByteArray(env, 0);
    }

    jbyte *in_bytes = (*env)->GetByteArrayElements(env, input, NULL);
    if (!in_bytes) return NULL;

    uint8_t *out_ptr = NULL;
    size_t out_len = 0;
    int rc = bh_cmix_compress((const uint8_t *)in_bytes, (size_t)len, &out_ptr, &out_len);
    (*env)->ReleaseByteArrayElements(env, input, in_bytes, JNI_ABORT);

    if (rc != 0 || !out_ptr) {
        if (out_ptr) bh_free(out_ptr);
        return NULL;
    }

    jbyteArray res = (*env)->NewByteArray(env, (jsize)out_len);
    if (res && out_len > 0) {
        (*env)->SetByteArrayRegion(env, res, 0, (jsize)out_len, (const jbyte *)out_ptr);
    }
    bh_free(out_ptr);
    return res;
}

JNIEXPORT jbyteArray JNICALL
Java_com_blackhole_compress_NativeKernel_cmixDecompress(
    JNIEnv *env, jclass clazz, jbyteArray payload, jint out_len
) {
    (void)clazz;
    if (!payload || out_len < 0) return NULL;
    if (out_len == 0) {
        return (*env)->NewByteArray(env, 0);
    }

    jsize in_len = (*env)->GetArrayLength(env, payload);
    if (in_len < 0) return NULL;

    jbyte *in_bytes = (*env)->GetByteArrayElements(env, payload, NULL);
    if (!in_bytes) return NULL;

    uint8_t *out_buf = (uint8_t *)malloc((size_t)out_len);
    if (!out_buf) {
        (*env)->ReleaseByteArrayElements(env, payload, in_bytes, JNI_ABORT);
        return NULL;
    }

    int rc = bh_cmix_decompress((const uint8_t *)in_bytes, (size_t)in_len, out_buf, (size_t)out_len);
    (*env)->ReleaseByteArrayElements(env, payload, in_bytes, JNI_ABORT);

    if (rc != 0) {
        free(out_buf);
        return NULL;
    }

    jbyteArray res = (*env)->NewByteArray(env, out_len);
    if (res) {
        (*env)->SetByteArrayRegion(env, res, 0, out_len, (const jbyte *)out_buf);
    }
    free(out_buf);
    return res;
}

JNIEXPORT jbyteArray JNICALL
Java_com_blackhole_compress_NativeKernel_prankForward(JNIEnv *env, jclass clazz, jbyteArray input) {
    (void)clazz;
    if (!input) return NULL;
    jsize len = (*env)->GetArrayLength(env, input);
    if (len < 0) return NULL;

    jbyte *in_bytes = (*env)->GetByteArrayElements(env, input, NULL);
    if (!in_bytes) return NULL;

    uint8_t *out_ptr = NULL;
    size_t out_len = 0;
    int rc = bh_prank_forward((const uint8_t *)in_bytes, (size_t)len, &out_ptr, &out_len, NULL, NULL);
    (*env)->ReleaseByteArrayElements(env, input, in_bytes, JNI_ABORT);

    if (rc != 0 || !out_ptr) {
        if (out_ptr) bh_free(out_ptr);
        return NULL;
    }

    jbyteArray res = (*env)->NewByteArray(env, (jsize)out_len);
    if (res && out_len > 0) {
        (*env)->SetByteArrayRegion(env, res, 0, (jsize)out_len, (const jbyte *)out_ptr);
    }
    bh_free(out_ptr);
    return res;
}

JNIEXPORT jbyteArray JNICALL
Java_com_blackhole_compress_NativeKernel_prankInverse(JNIEnv *env, jclass clazz, jbyteArray payload) {
    (void)clazz;
    if (!payload) return NULL;
    jsize in_len = (*env)->GetArrayLength(env, payload);
    if (in_len < 12) return NULL;

    jbyte *in_bytes = (*env)->GetByteArrayElements(env, payload, NULL);
    if (!in_bytes) return NULL;

    uint8_t *out_ptr = NULL;
    size_t out_len = 0;
    int rc = bh_prank_inverse((const uint8_t *)in_bytes, (size_t)in_len, &out_ptr, &out_len);
    (*env)->ReleaseByteArrayElements(env, payload, in_bytes, JNI_ABORT);

    if (rc != 0 || !out_ptr) {
        if (out_ptr) bh_free(out_ptr);
        return NULL;
    }

    jbyteArray res = (*env)->NewByteArray(env, (jsize)out_len);
    if (res && out_len > 0) {
        (*env)->SetByteArrayRegion(env, res, 0, (jsize)out_len, (const jbyte *)out_ptr);
    }
    bh_free(out_ptr);
    return res;
}

# Philox counter generation and the MOD RANDOM stream interface.

"""Philox4x32-10, shared by placement and MOD streams. [Salmon et al., SC11](https://thesalmons.org/john/random123/papers/random123sc11.pdf)."""
@inline function random_words(a::UInt32, b::UInt32, c::UInt32, d::UInt32,
    key0::UInt32, key1::UInt32)
    for _ in 1:10
        product0 = UInt64(0xd2511f53) * UInt64(a)
        product1 = UInt64(0xcd9e8d57) * UInt64(c)
        a, b, c, d = ((product1 >> 32) % UInt32) ⊻ b ⊻ key0,
        product1 % UInt32,
        ((product0 >> 32) % UInt32) ⊻ d ⊻ key1,
        product0 % UInt32
        key0 += UInt32(0x9e3779b9)
        key1 += UInt32(0xbb67ae85)
    end
    return a, b, c, d
end

@inline function refresh_random_words!(context, row, column)
    counter = context.rng_counters[row, column]
    offset = 3 * (column - 1)
    a, b = (counter >> 2) % UInt32, context.rng_keys[row, offset + 3] % UInt32
    c, d = context.rng_keys[row, offset + 1] % UInt32, context.rng_keys[row, offset + 2] % UInt32
    a, b, c, d = random_words(a, b, c, d, context.seed % UInt32, UInt32(0))
    offset = 4 * (column - 1)
    context.rng_words[row, offset + 1] = a
    context.rng_words[row, offset + 2] = b
    context.rng_words[row, offset + 3] = c
    context.rng_words[row, offset + 4] = d
    return nothing
end

@inline function uniform_random!(context, row, stream)
    column = Int(stream)
    counter = context.rng_counters[row, column]
    which = Int(counter & UInt64(3))
    word = context.rng_words[row, 4 * (column - 1) + which + 1]
    next_counter = (counter + UInt64(1)) & UInt64(0x3ffffffff)
    context.rng_counters[row, column] = next_counter
    if which == 3
        # NEURON's Random123 stream buffers the next four words when the fourth
        # is consumed. Changing the stream IDs preserves those buffered words.
        if next_counter == 0
            offset = 3 * (column - 1)
            for index in (offset + 3, offset + 1, offset + 2)
                value = (context.rng_keys[row, index] + UInt64(1)) % UInt32
                context.rng_keys[row, index] = UInt64(value)
                value != 0 && break
            end
        end
        refresh_random_words!(context, row, column)
    end
    # Convert Random123 words to NEURON's open interval in FP64.
    return (Float64(word) + 1.0) * (1.0 / 4294967297.0)
end

@inline function normal_random!(context, row, stream)
    while true
        first = 2.0 * uniform_random!(context, row, stream) - 1.0
        second = 2.0 * uniform_random!(context, row, stream) - 1.0
        radius = first * first + second * second
        radius <= 1.0 && return first * sqrt(-2.0 * log(radius) / radius)
    end
end

@inline function set_random_sequence!(context, row, stream, sequence)
    bounded = 0.0 <= sequence <= Float64(0xffffffffff) ? sequence : 0.0
    context.rng_counters[row, Int(stream)] = UInt64(trunc(bounded)) & UInt64(0x3ffffffff)
    refresh_random_words!(context, row, Int(stream))
    return 0.0
end

@inline function set_random_ids!(context, row, stream, first, second, third = 0.0)
    offset = 3 * (Int(stream) - 1)
    context.rng_keys[row, offset + 1] = UInt64(UInt32(trunc(first)))
    context.rng_keys[row, offset + 2] = UInt64(UInt32(trunc(second)))
    context.rng_keys[row, offset + 3] = UInt64(UInt32(trunc(third)))
    # Match nrnran123_setids: retain the sequence and the already generated words.
    # A subsequent random_setseq regenerates them immediately with the new IDs.
    return 0.0
end

function initialize_random_kernel!(context, stream_id::UInt32)
    row = Int64(blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    row > length(context.logical_ids) && return nothing
    identity = context.logical_ids[row]
    for stream in axes(context.rng_counters, 2)
        offset = 3 * (stream - 1)
        context.rng_keys[row, offset + 1] = UInt64(identity % UInt32)
        context.rng_keys[row, offset + 2] = identity >> 32
        context.rng_keys[row, offset + 3] = UInt64(stream_id) + UInt64(stream - 1)
        set_random_sequence!(context, row, stream, 0.0)
    end
    return nothing
end

-- session, loads, trajectory, orphans, request index, journal, [inflight]; action, epoch, backend, sandbox, context, recovery, endpoint, owner
local old = redis.call('HGET', KEYS[1], 'backend')
local epoch = redis.call('HGET', KEYS[1], 'epoch')
local state = redis.call('HGET', KEYS[1], 'state')
local function detach()
    local sandbox = redis.call('HGET', KEYS[1], 'sandbox_id')
    if sandbox then redis.call('HSET', KEYS[4], sandbox, old) end
    if old and redis.call('HINCRBY', KEYS[2], old, -1) == 0 then
        redis.call('HDEL', KEYS[2], old)
    end
end
if ARGV[1] == 'close' then
    redis.call('HSET', KEYS[3], 'state', 'session_closed')
    redis.call('EXPIRE', KEYS[3], 3600)  -- turns away late calls; a call's deadline is far shorter
    if state and state ~= 'Closed' then
        detach()
        redis.call('HDEL', KEYS[1], 'backend', 'sandbox_id', 'ctx_id')
        redis.call('HSET', KEYS[1], 'state', 'Closed')
        redis.call('HINCRBY', KEYS[1], 'epoch', 1)
        redis.call('EXPIRE', KEYS[1], 3600)
    end
    for _, req in ipairs(redis.call('SMEMBERS', KEYS[5])) do redis.call('EXPIRE', req, 3600) end
    redis.call('DEL', KEYS[5], KEYS[6])
    return 1
end
if ARGV[1] == 'activate' and state == 'Creating' then
    if (redis.call('HGET', KEYS[1], 'creator') or '') ~= ARGV[8] then return 0 end
    redis.call('HSET', KEYS[1], 'sandbox_id', ARGV[4], 'ctx_id', ARGV[5], 'endpoint', ARGV[7], 'state', 'Active')
    redis.call('HDEL', KEYS[1], 'creator')
    return 1
end
if epoch ~= ARGV[2] then return 0 end
if ARGV[1] == 'fence' and state == 'Active' then
    local t = redis.call('TIME')
    redis.call('HSET', KEYS[1], 'state', 'Recovering', 'fenced_at_ms',
        tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000),
        'recovery_reason', ARGV[3] or 'explicit_fence')
    return redis.call('HINCRBY', KEYS[1], 'epoch', 1)
end
if ARGV[1] == 'restore' and state == 'Recovering' then
    if redis.call('GET', KEYS[7]) ~= ARGV[8] then return 0 end
    detach()
    redis.call('HINCRBY', KEYS[2], ARGV[3], 1)
    local t = redis.call('TIME')
    local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
    local fenced = tonumber(redis.call('HGET', KEYS[1], 'fenced_at_ms'))
    redis.call('HSET', KEYS[1], 'state', 'Active', 'backend', ARGV[3], 'recovery_ms', now - fenced,
        'sandbox_id', ARGV[4], 'ctx_id', ARGV[5], 'recovered', ARGV[6], 'endpoint', ARGV[7])
    return 1
end
return 0

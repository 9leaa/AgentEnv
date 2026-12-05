-- calls, request, inflight, trajectory, session, result, wait, journal, dlq
-- group, message, owner, turn, payload, journal entry, dlq entry, blocked state
if redis.call('GET', KEYS[3]) ~= ARGV[3] or redis.call('HGET', KEYS[2], 'owner') ~= ARGV[3] then
    return 0
end
local epoch = redis.call('HGET', KEYS[5], 'epoch') or '0'
if epoch ~= redis.call('HGET', KEYS[2], 'epoch') then return 0 end
if redis.call('HGET', KEYS[2], 'state') ~= 'running' or redis.call('EXISTS', KEYS[6]) == 1 then return 0 end
if redis.call('HGET', KEYS[2], 'message') ~= ARGV[2] then return 0 end
redis.call('SET', KEYS[6], ARGV[5], 'EX', 3600)
redis.call('HSET', KEYS[2], 'state', 'done')
redis.call('HSET', KEYS[4], 'turn', ARGV[4])
if ARGV[8] ~= '' then redis.call('HSET', KEYS[4], 'state', ARGV[8]) end
if ARGV[6] ~= '' then redis.call('RPUSH', KEYS[8], ARGV[6]) end
if ARGV[7] ~= '' then redis.call('XADD', KEYS[9], '*', 'entry', ARGV[7]) end
redis.call('LPUSH', KEYS[7], 'ready')
redis.call('EXPIRE', KEYS[7], 120)
redis.call('XACK', KEYS[1], ARGV[1], ARGV[2])
redis.call('DEL', KEYS[3])
return 1

-- stream; retained length. Never trim unread or pending messages for any group.
if redis.call('XLEN', KEYS[1]) <= tonumber(ARGV[1]) then return 0 end
local function before(a, b)
    local am, as = string.match(a, '^(%d+)%-(%d+)$')
    local bm, bs = string.match(b, '^(%d+)%-(%d+)$')
    return tonumber(am) < tonumber(bm) or (am == bm and tonumber(as) < tonumber(bs))
end
local cutoff = nil
for _, group in ipairs(redis.call('XINFO', 'GROUPS', KEYS[1])) do
    local values = {}
    for i = 1, #group, 2 do values[group[i]] = group[i + 1] end
    local pending = redis.call('XPENDING', KEYS[1], values.name)
    local limit = pending[2] or values['last-delivered-id']
    if not cutoff or before(limit, cutoff) then cutoff = limit end
end
if not cutoff then return 0 end
return redis.call('XTRIM', KEYS[1], 'MINID', '~', cutoff)

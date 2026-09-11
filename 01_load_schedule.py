from pathlib import Path

import fastf1

# 找到这个脚本所在的项目文件夹
project_dir = Path(__file__).resolve().parent

# 创建缓存文件夹，用来保存下载过的数据
cache_dir = project_dir / "cache"
cache_dir.mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(cache_dir))

# 获取 2026 年赛程，排除季前测试
schedule = fastf1.get_event_schedule(
    2026,
    include_testing=False,
)

# 选出我们想看的四列
columns = ["RoundNumber", "EventName", "Country", "EventDate"]

print(schedule[columns].to_string(index=False))

import pytest
import os
import subprocess
import time
import json
from pathlib import Path
from run_proxy import setup_proxy, teardown_proxy, generate_proxy_endpoints
from run_vllm_mock import strart_vllm_mock, cleanup_subprocess
from port_manager import find_free_port,load_ports

from collections import defaultdict
import port_manager
import requests
import concurrent.futures
import random

# Configuration
PREFILL_NUM = 4
DECODE_NUM = 4
proxy_port = 7000
prefill_port_list = None
decode_port_list = None
CUR_DIR = Path(__file__).parent
proxy_script_path = f"{CUR_DIR}/../../../omni/accelerators/sched/omni_proxy/omni_proxy.sh"

@pytest.fixture(scope="module")
def setup_teardown():
    global proxy_port
    global prefill_port_list
    global decode_port_list

    if os.getenv("SKIP_FIXTURE") == "1":
        ports = port_manager.get_ports_from_file()
        proxy_port = ports["proxy_port"]
        prefill_port_list = ports["prefill"]
        decode_port_list = ports["decode"]
        print(f"\n[DEBUG] Skipping setup/teardown, {proxy_port=}, {prefill_port_list=}, {decode_port_list=}")
        yield
        return

    ports = port_manager.load_ports(PREFILL_NUM, DECODE_NUM)
    proxy_port = ports["proxy_port"]
    prefill_port_list = ports["prefill"]
    decode_port_list = ports["decode"]

    ret = setup_proxy(proxy_port, prefill_port_list, decode_port_list)
    if not ret == 0:
        pytest.fail(f"Start proxy fail")

    processes = strart_vllm_mock(PREFILL_NUM, DECODE_NUM)
    if not processes:
        pytest.fail(f"Start vllm fail")

    yield

    teardown_proxy()
    print(f"\n[TEARDOWN] Shutting down {PREFILL_NUM + DECODE_NUM} instances...")
    cleanup_subprocess(processes)

def setup_proxy_basic(proxy_port=7000, prefill_port_list=None, decode_port_list=None):
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = '123'
    ports = load_ports(PREFILL_NUM, DECODE_NUM)
    prefill_list = generate_proxy_endpoints(ports["prefill"])
    decode_list = generate_proxy_endpoints(ports["decode"])
    try:
        cmd = [
            "bash", proxy_script_path,
            "--nginx-conf-file", f"{CUR_DIR}/nginx_balance.conf",
            "--core-num", "4",
            "--listen-port", f"{proxy_port}",
            "--prefill-endpoints", prefill_list,
            "--decode-endpoints", decode_list,
            "--log-file", f"{CUR_DIR}/nginx_error_balance.log",
            "--log-level", "info",
            "--access-log-file", f"{CUR_DIR}/nginx_access_balance.log",
            "--stream-ops", "add",
            "--no-reuseport",
            "--keepalive-nginx"
        ]
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=True
        )
        print(f"[SETUP] Script succeeded. Output:\n{result.stdout}")
        return 0
    except subprocess.CalledProcessError as e:
        error_msg = (
            f"Setup script failed with exit code {e.returncode}.\n"
            f"STDERR: {e.stderr}\n"
            f"STDOUT: {e.stdout}"
        )
        print(error_msg)
        return 1

def setup_proxy_earliest(proxy_port=7000, prefill_port_list=None, decode_port_list=None):
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = '123'
    ports = load_ports(PREFILL_NUM, DECODE_NUM)
    prefill_list = generate_proxy_endpoints(ports["prefill"])
    decode_list = generate_proxy_endpoints(ports["decode"])
    try:
        cmd = [
            "bash", proxy_script_path,
            "--nginx-conf-file", f"{CUR_DIR}/nginx_balance.conf",
            "--core-num", "4",
            "--listen-port", f"{proxy_port}",
            "--prefill-endpoints", prefill_list,
            "--decode-endpoints", decode_list,
            "--log-file", f"{CUR_DIR}/nginx_error_balance.log",
            "--log-level", "info",
            "--access-log-file", f"{CUR_DIR}/nginx_access_balance.log",
            "--stream-ops", "add",
            "--omni-proxy-schedule-algo", "earliest_batch",
            "--no-reuseport",
            "--keepalive-nginx"
        ]
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=True
        )
        print(f"[SETUP] Script succeeded. Output:\n{result.stdout}")
        return 0
    except subprocess.CalledProcessError as e:
        error_msg = (
            f"Setup script failed with exit code {e.returncode}.\n"
            f"STDERR: {e.stderr}\n"
            f"STDOUT: {e.stdout}"
        )
        print(error_msg)
        return 1

def setup_proxy_apc(proxy_port=7000, prefill_port_list=None, decode_port_list=None):
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = '123'
    ports = load_ports(PREFILL_NUM, DECODE_NUM)
    prefill_list = generate_proxy_endpoints(ports["prefill"])
    decode_list = generate_proxy_endpoints(ports["decode"])
    try:
        cmd = [
            "bash", proxy_script_path,
            "--nginx-conf-file", f"{CUR_DIR}/nginx_balance.conf",
            "--core-num", "4",
            "--listen-port", f"{proxy_port}",
            "--prefill-endpoints", prefill_list,
            "--decode-endpoints", decode_list,
            "--log-file", f"{CUR_DIR}/nginx_error_balance.log",
            "--log-level", "info",
            "--access-log-file", f"{CUR_DIR}/nginx_access_balance.log",
            "--stream-ops", "add",
            "--omni-proxy-model-path", f"{CUR_DIR}/mock_model",
            "--no-reuseport",
            "--keepalive-nginx"
        ]
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=True
        )
        print(f"[SETUP] Script succeeded. Output:\n{result.stdout}")
        return 0
    except subprocess.CalledProcessError as e:
        error_msg = (
            f"Setup script failed with exit code {e.returncode}.\n"
            f"STDERR: {e.stderr}\n"
            f"STDOUT: {e.stdout}"
        )
        print(error_msg)
        return 1

def fetch_post(url, headers, data):
    try:
        response = requests.post(url, headers=headers, json=data, timeout=5)  
        return {
            "url": url,
            "status": response.status_code,
            "text": response.text[:200] + "..." if len(response.text) > 200 else response.text
        }
    except requests.exceptions.RequestException as e:
        return {
            "url": url,
            "error": str(e)
        }

def teardown_proxy_balance():
    try:
        cmd = "kill -QUIT $(ps -ef --sort=-lstart | grep 'nginx: master' | grep -v grep | head -n1 | awk '{print $2}')"
        
        print(f"\n[TEARDOWN] Stopping proxy with command: {cmd}")
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            check=True
        )
        print(f"[TEARDOWN] Script succeeded. Output:\n{result.stdout}")
    except subprocess.CalledProcessError as e:
        error_msg = (
            f"Teardown script failed with exit code {e.returncode}.\n"
            f"STDERR: {e.stderr}\n"
            f"STDOUT: {e.stdout}"
        )
        print(error_msg)

def test_chat_completions_with_proxy_basic(setup_teardown):

    proxy_port = find_free_port()
    ret = setup_proxy_basic(proxy_port)
    if not ret == 0:
        pytest.fail(f"Start proxy fail")

    url = f"http://127.0.0.1:{proxy_port}/v1/chat/completions"  
    data = [
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:181
            "messages": [{"role": "user", "content": "On a crisp autumn morning, I wandered into an old alley tucked between high-rise buildings, where time seemed to slow down. The walls were stained with years of rain and sunlight, and a few ginkgo trees by the roadside dropped golden leaves that swirled in the gentle wind. An elderly tailor sat behind a wooden counter, his gnarled hands stitching a worn coat with meticulous care. A tabby cat curled on his windowsill, dozing off to the sound of his sewing machine. I stopped to watch, and he lifted his head with a warm smile, telling me this alley had been his home for forty years. He’d sewn clothes for generations of locals, from children’s tiny jackets to elders’ thick winter coats. As I chatted with him, a little girl ran by, holding a lollipop, and the tailor waved at her softly. When I left, the sun had climbed higher, gilding the alley’s corners. This quiet spot, far from the city’s hustle, held simple warmth that made the ordinary day feel precious and unforgettable. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:1123
            "messages": [{"role": "user", "content": "Last summer, driven by a deep passion for biodiversity conservation, I joined a wilderness exploration team composed of biologists, photographers, and local guides, heading to a remote mountain valley nestled in the southwest of China. Our core mission was to conduct a comprehensive survey of the local flora and fauna, recording their distribution and living conditions to provide data support for potential ecological protection initiatives. The journey proved far more arduous than I had anticipated—we trekked for three consecutive days through primeval dense forests, where towering ancient trees intertwined their crowns, blocking most of the sunlight. Only scattered beams of light managed to filter through the canopy, casting dappled shadows on the thick layer of humus beneath our feet. The air was perpetually thick with the earthy scent of damp soil, mixed with the sweet fragrance of wild flowers like rhododendrons and osmanthus, and the faint mustiness of decaying leaves. Our boots sank into the soft mud at every step, and we had to wield machetes to clear the tangled vines that blocked our path, our clothes soaked through with sweat and mist by the end of each day. On the fourth morning, as we crossed a shallow stream with crystal-clear water gurgling over smooth pebbles, Lin, our team's ornithologist, suddenly froze and gestured for us to be quiet. Following her gaze, we spotted a young red-crowned crane lying weakly by the bank, its snow-white feathers matted with mud and grass, and its left wing drooping lifelessly. The crane's bright red crown, which should have been vivid and striking, looked dull, and it let out occasional faint chirps that were full of pain. We rushed over as carefully as possible, fearing that any sudden movement would startle the already fragile creature. Kneeling down gently, we found a deep, jagged gash on its wing, the edges of which were still oozing dark red blood. “It's likely caused by a hunter's trap,” our guide, Uncle Wang, whispered, his face grave. “Poachers often set wire traps here to catch wild birds and animals.” We immediately took out the first-aid kit we carried with us, disinfected the wound with iodophor, and gently wrapped it with sterile gauze, taking extra care not to exert too much pressure. Then, two strong team members fashioned a simple stretcher with bamboo poles and canvas, carefully lifting the crane onto it and carrying it to our temporary campsite. Back at the campsite, we cleared a dry, shaded area and built a small enclosure with thick branches and dry leaves, laying a layer of soft moss at the bottom to make it comfortable for the crane. In the days that followed, we established a rotation system to take care of it—someone was always responsible for fetching fresh fish from the stream (we made sure to only catch small, abundant species to avoid disrupting the local ecosystem), changing its dressing, and cleaning the enclosure. At first, the crane was extremely wary of us. Whenever we approached, it would flail its good wing frantically, let out hoarse, threatening cries, and try to huddle in the corner of the enclosure. Even when we placed fish and clean water in front of it, it would refuse to eat, as if fearing the food was poisoned. We didn't push it; instead, we stayed a few meters away, talking to it in soft, gentle voices, letting it gradually get used to our presence.  Slowly but surely, the crane's wariness faded. After three days, it would tentatively peck at the fish when we placed them down, and when we approached to change its dressing, it no longer flailed its wings, but instead tilted its head slightly, as if understanding that we were trying to help it. One morning, I was changing its gauze when it suddenly rubbed its head gently against my hand—its feathers were soft and warm, and that small gesture made my heart fill with warmth, as if all our efforts had been worthwhile. While taking care of the crane, we didn't stop our exploration work. We divided into small groups, investigating different areas of the valley and recording every detail meticulously. We photographed rare alpine azaleas that bloomed on steep cliffs, their petals ranging from bright pink to deep purple; we noted the tracks of sambar deer and red pandas in the mud by the stream, and even heard the faint call of a golden monkey deep in the forest. However, we also witnessed disturbing scenes: large areas of forest had been cut down, leaving only stumps and scattered branches; we found several abandoned wire traps and empty bullet casings, evidence of illegal poaching. Every time we saw these, our hearts grew heavy—this beautiful valley, with its rich biodiversity, was under severe threat. One evening, the weather suddenly took a turn for the worse. Dark clouds gathered over the valley, and strong winds began to howl, bending the treetops. Before we could fully secure our tents, a heavy rain poured down, the raindrops as big as beans, beating against the tent canvas with a loud “thud-thud” sound. Within minutes, the ground turned into a muddy mess, and water began to accumulate in low-lying areas of the campsite—including the crane's enclosure. We didn't hesitate for a second; several of us grabbed raincoats and rushed to the enclosure. The crane was huddled in the corner, trembling with fear, its feathers soaked through. We quickly dismantled the enclosure, carefully lifted the crane, and carried it to a higher, drier area near our tents. We propped up a large tarpaulin to shield it from the rain, and several of us huddled around it, using our own bodies to block the wind. The crane leaned closely against us, its soft feathers brushing our hands, and it no longer made any cries—just stayed quietly by our side, as if it knew we were protecting it. The rain lasted for nearly two hours. When it finally stopped, the sky cleared up, and a beautiful rainbow arched over the valley, its seven colors shining brightly against the blue sky. At that moment, the crane suddenly let out a clear, loud cry—its first loud cry since we found it. The cry echoed through the mountains, crisp and resonant. We all cheered, hugging each other with excitement; we knew that this cry was a sign of its recovery, a testament to its growing strength. Two weeks later, the crane's wound had healed significantly—the gash had scabbed over, and it could flap its left wing slightly without showing signs of pain. We decided to test its flying ability, leading it to an open meadow covered in lush wild clover. At first, it took a few tentative steps, flapping both wings gently to get used to the feeling. Then, with a sudden burst of strength, it spread its wings wide and soared a few meters above the ground, hovering for a moment before landing steadily. We clapped and cheered loudly; tears of joy filled my eyes as I watched it—this little creature, which had been on the verge of death, was now able to fly again. Another week passed, and the crane's flying skills became more proficient. On a bright, windless morning, we decided it was time to let it return to the wild. We took it to a high slope on the edge of the valley, where a flock of red-crowned cranes was circling in the sky, their clear cries echoing back and forth. As soon as our little crane heard the calls, it lifted its head, let out a loud response, then spread its wings and soared into the air. It circled above us three times—slowly, as if saying goodbye—then flew toward the flock, joining them seamlessly. We stood there, watching them fly toward the distant mountains until they disappeared from sight, our hearts filled with both sadness and pride. As we packed up our campsite to leave, we all felt a deep sense of fulfillment. We had not only rescued an injured red-crowned crane but also completed a comprehensive survey of the valley's ecosystem, recording dozens of rare plant and animal species and documenting the threats posed by illegal logging and poaching. After returning, we sorted out all the data and photos, submitting a detailed report to the local environmental protection bureau. To our delight, the bureau attached great importance to our report, launching a protection program for the valley within a month. They set up a nature reserve, stationed rangers to patrol regularly, and carried out publicity campaigns to raise local residents' awareness of ecological protection, effectively curbing illegal logging and poaching. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:450
            "messages": [{"role": "user", "content": "In the old town's central street, there's a small repair shop run by Uncle Chen, who fixes everything from broken watches to faded umbrellas. The shop is no bigger than ten square meters, with shelves lined with all kinds of small parts—tiny screws, clock gears, and colorful threads. A vintage radio sits on the counter, playing soft folk songs that match the slow pace of the old town. I often go there to fix my old bicycle or get my watch adjusted, and every time, Uncle Chen greets me with a gentle smile, his hands always stained with oil but his eyes clear and warm. Last month, my favorite childhood watch stopped working—it was a gift from my grandfather, with a worn leather strap and a dial that had faded over the years. I was worried Uncle Chen couldn't fix it, but he took it carefully, turning it over in his hands and examining every part with a magnifying glass. He told me the mainspring was broken, a common problem for old watches, and that he had a matching part in his collection. For three days, he worked on it after closing time, carefully replacing the spring and adjusting the gears, his movements slow but precise. When I went to pick it up, the watch ticked steadily, and the dial, which had been dull, was polished to a soft shine. I tried to pay him more, but he shook his head, saying the watch carried precious memories and that fixing it was a pleasure. Uncle Chen never rushes his work, no matter how busy he is. Once, a mother brought in a broken music box that her daughter had cherished since childhood. The box's mechanism was stuck, and many repair shops had turned her down. Uncle Chen spent a whole week taking it apart, cleaning each tiny part, and fixing the stuck gears. When the music box played its soft tune again, the little girl clapped her hands in joy, and Uncle Chen's face lit up like a child's. He also knows everyone in the old town by name, remembering their little habits—Mr. Li likes his clocks to be five minutes fast, Aunt Wang's umbrella needs extra strong ribs, and the kids always come to him for lollipops hidden in a jar under the counter. The shop is more than a repair place; it's a gathering spot for the townsfolk. On slow afternoons, neighbors drop by to chat, share stories, or just sit and listen to the radio. Uncle Chen never minds, offering them a cup of hot tea and joining in the conversations, his laughter mixing with the ticking of clocks and the rustle of wind outside. As the old town slowly changes, with new shops opening and old ones closing, Uncle Chen's repair shop remains unchanged, a small haven of warmth and nostalgia. It reminds me that in a world that's always rushing forward, there are still people who take their time, cherishing every small thing and treating every job with care. Fixing broken things isn't just about repairing objects—it's about mending memories, preserving the little joys that make life warm and meaningful. Every time I walk past the shop, hearing the ticking of clocks and the soft folk songs, I feel a sense of peace, knowing that some things will always stay the same, holding the best parts of the old town's stories. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:164
            "messages": [{"role": "user", "content": "The first snow of winter fell quietly last night, covering the world in a soft white blanket. I stepped outside early in the morning, and the air was cold and fresh, carrying the faint scent of pine. The rooftops, trees, and paths were all covered in thick snow, untouched except for a few bird footprints that wound like tiny lines across the yard. A group of sparrows hopped on the snow, pecking at the seeds I'd scattered the day before, their feathers fluffed up against the cold. I walked to the small lake nearby; its surface was frozen over, glistening like a piece of clear jade in the sunlight. The branches of the willows hung heavy with snow, bending slightly as the wind blew, sending tiny snowflakes dancing through the air. This quiet, snowy morning felt like a gentle hug, calming all the restlessness in my heart and making every ordinary moment feel magical. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },        
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:267
            "messages": [{"role": "user", "content": "When the autumn harvest ended, the village was bathed in golden sunlight, with piles of corn cobs stacked against the walls and dried chilis hanging from the eaves, adding a bright red touch to the golden scene. Aunt Liu, who lives next door, invited our family to help her dig sweet potatoes in her field—her husband was away working, and she couldn't finish the work alone. We arrived early, carrying baskets and small shovels, and the field was full of green sweet potato vines, sprawling across the soil. My father taught me to dig gently along the vines, careful not to damage the sweet potatoes hidden underground. As we dug, the sweet potatoes rolled out one by one, round and plump, covered in wet soil that smelled of earth. Aunt Liu chatted as she worked, telling us how she'd planted the seedlings in spring, watering them every day and pulling weeds carefully. By noon, we'd filled several baskets, and Aunt Liu insisted on cooking a meal for us. She steamed some sweet potatoes, fried crispy potato slices, and made a bowl of warm sweet potato porridge, which tasted sweet and fragrant. After lunch, the neighbors came by one after another, some bringing fresh vegetables, some carrying a bag of rice, to thank Aunt Liu for her help during their harvest. She laughed and invited everyone to take some sweet potatoes home, saying the harvest was meant to be shared. As the sun set, we walked home with a bag of sweet potatoes, the sky turning a soft orange. This small act of help and sharing made the autumn feel warmer, reminding me that in the village, neighbors are like family, and every harvest brings not just food, but the warmth of mutual care that binds everyone together. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        }
    ]

    start_time = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers = len(data)) as executor: 
        future_to_data = {}
        
        for d in data:
            headers = {
                "Content-Type": "application/json",
                "X-Request-Id": f"{''.join(random.choices('123456789', k=5))}",
            }
            future = executor.submit(fetch_post, url, headers, d)
            
            future_to_data[future] = d
            time.sleep(0.01) 
    for future in concurrent.futures.as_completed(future_to_data):
        result = future.result()
        results.append(result)

        print(f"Status: {result['status']}, Preview: {result['text']}")
        try:
            assert result['status'] == 200
        except AssertionError as e:
            teardown_proxy_balance()
    end_time = time.time()
    print(f"take: {end_time - start_time:.2f} seconds")
    log_file = f"{CUR_DIR}/nginx_access_balance.log"
    num_logs = 5
    print("\n=== verifying load balance ===")
    try:
        analyze_balance_basic(log_file, num_logs)
    
    except Exception as e:
        teardown_proxy_balance()
        print(f"\n=== verifying fail: {e} ===")
        raise
    print("\n=== verifying pass ===")
    teardown_proxy_balance()

def analyze_balance_basic(log_file, num_logs=5):
    if not os.path.exists(log_file):
        raise FileNotFoundError(f"log {log_file} does not exist")
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            logs = [line.strip() for line in f if line.strip()]
    except Exception as e:
        raise RuntimeError(f"failed to read log: {e}")
    
    if not logs:
        raise ValueError("empty log")
    parsed_logs = []
    for line in logs:
        try:
            data = parse_log_line(line) 
            if not data:
                continue
            parsed_logs.append({
                'prefill_idx': int(data['prefill_idx']),
                'decode_idx': int(data['decode_idx']),
                'promt_tks': int(data['promt_tks']),
                'decoded_tks': int(data['decoded_tks']),         
            })
        except KeyError as e:
            print(f"lack of description: {e} (origin log: {line[:100]}...)")

    if not parsed_logs:
        raise ValueError("could not find log")
    
    recent_logs = parsed_logs[-num_logs:]
    prefill_counts = {0:0,1:0,2:0,3:0}
    decode_counts = {0:0,1:0,2:0,3:0}
    prompt_decode_min_idx = 3
    prompt_prefill_min_idx = 3
    for req in recent_logs:
        if req['promt_tks'] == 164:
            prompt_prefill_min_idx = req['prefill_idx']
            prompt_decode_min_idx = req['decode_idx']
        prefill_counts[req['prefill_idx']] += 1
        decode_counts[req['decode_idx']] += 1
    assert prefill_counts[prompt_prefill_min_idx] == 2 
    assert decode_counts[prompt_decode_min_idx] == 2 

def test_chat_completions_with_proxy_earliest(setup_teardown):

    proxy_port = find_free_port()
    ret = setup_proxy_earliest(proxy_port)
    if not ret == 0:
        pytest.fail(f"Start proxy fail")
    #wait proxy service ready 
    time.sleep(5)
    url = f"http://127.0.0.1:{proxy_port}/v1/chat/completions"  

    data = [
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length: 167
            "messages": [{"role": "user", "content": "Morning light filtered through dense oak leaves, casting dappled shadows on the wooden cabin bookstore tucked in the forest. I pushed open the creaky door, and the air hit me with the rich scent of old paper and dried lavender. Shelves lined with books stood against the walls, some stacked on the floor beside a plush sofa where a tabby cat curled lazily. The owner, a young girl with braids, handed me a cup of hot herbal tea without a word, focusing on her book behind the counter. I picked a poetry collection and sat by the window, where bird chirps mixed with the rustle of leaves. A squirrel peeked in through the window, then scurried away quickly. By mid-morning, I'd finished half the book, sipping tea and watching sunlight shift on the pages. This hidden bookstore felt like a cozy haven, far from the world's noise, wrapping me in a quiet warmth that made time feel gentle and unhurried. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },   
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:273
            "messages": [{"role": "user", "content": "Late autumn found us heading to a quiet stream at the foot of the hill for a picnic, the air crisp and filled with the scent of fallen maple leaves and faint wild chrysanthemum fragrance. We spread a gingham checkered blanket on the soft grass, which was dotted with crumpled red and gold leaves, and laid out egg and ham sandwiches, plump grapes, crisp apples, and two thermoses of steaming hot cocoa topped with marshmallows. The stream flowed gently beside us, its clear water rushing over smooth gray stones, carrying fallen maple leaves that twirled like tiny boats drifting toward the distant valley. A few fluffy ducks swam by, quacking softly as they searched for food in the shallow water, and we tossed them small pieces of bread, watching them compete playfully and chase each other across the stream surface. My friend brought a worn acoustic guitar, strumming soft folk songs that mixed with the gurgling sound of the stream, while we chatted about our busy workdays and laughed at silly childhood memories we hadn't shared in years. We walked barefoot along the stream's mossy bank, picking up smooth, polished pebbles and vibrant red leaves to press in our notebooks later as tiny souvenirs. By mid-afternoon, the sun softened, painting the sky in pale orange and pink hues, and we built a small pile of flat stones by the water, each making a quiet wish for warm, cozy days ahead. When we packed up to leave, our pockets were full of pebbles and leaves, and our hearts light with pure, unfiltered joy. This simple picnic, surrounded by autumn's breathtaking beauty and dear friends, felt like a precious gift, reminding us that the best moments in life are often the quiet, unplanned ones that linger in our hearts long after they end. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },             
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:481
            "messages": [{"role": "user", "content": "Tucked in the basement of an old apartment building is a tiny clock repair shop, its sign reading Time Keeper hanging crookedly above the door, the paint chipped at the edges as if worn thin by the passage of years. The owner is Mr. Torres, an elderly man with silver hair combed neatly and glasses perched on his nose, who has fixed clocks for over forty years. His sleeves are always rolled up to his elbows, revealing forearms crisscrossed with faint scars—souvenirs of a lifetime spent handling sharp tools and delicate parts. The shop is filled with clocks of all sizes: pocket watches with delicate chains coiled beside them, wall clocks with faded floral patterns or vintage advertisements painted on their faces, and antique grandfather clocks standing sentinel in the corners, their pendulums swinging back and forth in slow, steady arcs, their ticking forming a soft, rhythmic symphony that wraps around the room. Every surface is covered in tiny gears, screws and springs, organized in small metal boxes labeled with careful, slanted handwriting. A brass lamp with a frayed cord casts a warm, golden glow over his workbench, and a half-empty mug of lukewarm tea sits beside a pile of old watchmaker's manuals. I brought him my late father's pocket watch, which had stopped working after years of being neglected in a dusty drawer—its leather strap cracked, its face smudged with time. Mr. Torres took it gently, his gnarled fingers brushing the dirt off the case before laying it on a deep blue velvet cloth. He leaned in, adjusting his glasses, and used a magnifying glass to examine every part with the patience of someone studying a treasure. He told me the balance wheel was broken, a common issue for old pocket watches that had been left unused, and that he had a matching part from a vintage watch he'd restored years ago, tucked away in one of his metal boxes. For three days, I visited him after work, watching his hands move with surprising precision, tweezers in one hand and a small screwdriver in the other, assembling and adjusting the tiny parts, his eyes never leaving the watch. He shared stories as he worked—how a soldier once brought a pocket watch that had stopped during the war, its case dented by a bullet, and how the man had cried when he heard it tick again, saying it was the only thing he'd kept from his time in the service; how a bride left her wedding clock to be fixed after it fell during the ceremony, its glass shattered but the engraving of their names still clear; how every clock, no matter how simple or ornate, carries its owner's memories, etched into every tick and tock. When I picked up the watch, he handed it to me with a soft smile. I pressed it to my ear, and the steady, clear tick echoed warmly, just as I remembered it from my childhood, when my father would pull it out of his pocket to check the time before tucking me into bed. I tried to pay extra, slipping an extra bill across the counter, but he shook his head, pushing it back. Clocks don't just keep time; they hold moments, he said, his voice gentle but firm. Fixing them is honoring those moments, not a job to be overcharged for. As I left, the shop's clocks ticked in unison, a quiet tribute to the man who dedicated his life to mending time and the precious memories tied to it, the sound lingering in my ears long after I climbed the stairs back to the busy street above. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length: 985
            "messages": [{"role": "user", "content": "The ancient city of Dali is not just famous for its crystal-clear Erhai Lake and cloud-kissed Cangshan Mountain, but also for its traditional tie-dye craft, which has been passed down through generations like a blue thread weaving through time. Last summer, I wandered through the cobblestone streets of Dali's old town, where the scent of osmanthus and roasted chestnuts mingled in the breeze, and was drawn to a faint indigo fragrance drifting from a lane off the main road. Following the scent, I found a small courtyard with white walls and blue tiles, its wooden gate half-open—this was the tie-dye workshop run by Grandma Zhou, an elderly craftswoman in her eighties who is one of the city's last master tie-dyers. Pushing the gate open, I was greeted by a sea of blue: large pieces of cotton cloth hung from bamboo poles crisscrossing the courtyard, dyed in varying shades of indigo—from pale sky blue to deep navy—adorned with patterns of plump peonies, fluttering swallows and wispy clouds, fluttering gently in the wind like pieces of the sky fallen to earth. The courtyard's earthen floor was dotted with shallow wooden tubs filled with indigo dye, their surfaces shimmering with a faint iridescence, and bamboo racks lined the walls, holding bundles of undyed cotton cloth that smelled of sun and linen. A few potted chrysanthemums bloomed in the corner, their yellow petals contrasting softly with the blue-and-white surroundings, and an old wooden table in the center was covered with spools of white thread, scissors and wooden clamps, each tool worn smooth by years of use. Grandma Zhou was sitting at the table, her silver hair tied in a neat bun, her hands—wrinkled but nimble—tying knots on a piece of cloth. She looked up at me with a warm smile, her eyes crinkling like the folds of a well-loved book, and gestured for me to sit. Grandma Zhou taught me every step of tie-dye with the kind of patience that only comes from a lifetime of devotion to a craft. She started with selecting cotton cloth, spreading out several pieces on the table and running her fingers over the fabric. Only pure cotton can absorb the indigo dye well, she said, her voice soft but firm, it breathes with the dye, showing the most vivid and natural colors. Synthetic cloth is stiff; it can never capture the soul of tie-dye. She picked a piece of light gray cotton, its texture soft and slightly rough, and handed it to me. Then came the folding and tying—the most delicate part of the process. Grandma Zhou demonstrated first, folding the cloth into a fan shape with precise, even creases, then using white cotton thread to tie tight knots every few centimeters. The tighter the knot, the paler the color will be there, she explained, that's how we get the patterns—light and dark blue dancing together. I tried to follow her lead, but my hands trembled, and the folds kept slipping out of place. My first few knots were either too loose or too tight, and I felt my cheeks flush with frustration. Grandma Zhou didn't rush me; she simply took my hands in hers, her warm palms covering mine, and guided me through the motions. Tie-dye is not about perfection, she said, it's about listening to the cloth, feeling the thread. You have to be gentle, like you're holding a baby. After an hour of practice, I finally mastered the basic fan fold, and Grandma Zhou let me move on to the dyeing process. The indigo dye, she told me, was made from locally grown indigo plants—harvested in autumn, dried in the sun, ground into powder, and fermented in water with lime and wine for over a month. The fermentation is the most tricky part, she said, nodding at the tubs, too short, and the color is pale; too long, and it turns bitter and ruins the cloth. You have to check it every day, stirring it with a wooden stick and smelling it—when it smells like fermented wheat, it's just right. We dipped the tied cloth into the dye tub together, Grandma Zhou holding the edges while I pressed it down gently to ensure every part was soaked. Bubbles rose to the surface as the cloth absorbed the dye, and I watched in awe as the fabric turned a bright, almost neon green. Don't worry, Grandma Zhou laughed at my surprised expression, that's just the indigo reacting with the air. Wait until it dries—you'll see the magic. We hung the cloth on a bamboo rack in the sun, and as the wind blew, the green fabric slowly deepened, shifting first to teal, then to a rich, velvety indigo. It was a magical transformation, like watching a flower bloom in slow motion. During my stay at the workshop, I saw many tourists come and go, each drawn by the unique beauty of the tie-dye. One young couple from Shanghai spent an afternoon making matching scarves, their fingers tangled in thread as they laughed and teased each other. When they untied their finished scarves, the patterns were slightly lopsided, but they hugged each other tightly, saying the imperfection made them even more special. An elderly woman from overseas, whose grandparents were from Dali, cried when she held a tie-dye cloth, saying it smelled like her childhood memories of her grandmother's house. Grandma Zhou would sit with each visitor, sharing stories of the craft, and never failed to give them a small piece of dyed cloth as a souvenir. Grandma Zhou's granddaughter, Xiao Yue, a young woman in her twenties with a bright smile, also learned the craft from her. She told me she had studied design in college and had returned to Dali specifically to help Grandma Zhou preserve the tie-dye tradition. When I was little, I thought Grandma's work was boring, she admitted, as she helped me hang a dyed cloth, but when I went to college, I realized how unique and precious this craft is. Young people in the city love traditional things now, but they don't know where to find them. She pulled out her phone, showing me sketches of tie-dye products she'd designed—phone cases, tote bags, and even modern-style dresses, all incorporating traditional tie-dye patterns. I plan to open an online store soon, she said, her eyes shining with excitement, to sell our products and share videos of the tie-dye process. I want more people to know that tie-dye isn't just an old craft—it's something that can be modern and beautiful too. One sunny afternoon, Grandma Zhou suggested we make a large piece of cloth with a pattern of cherry blossoms, a design she had created for her late daughter decades ago. My daughter loved cherry blossoms, she said, her voice soft with nostalgia, every spring, we'd go to Cangshan Mountain to see them. I made her a cherry blossom tie-dye quilt when she got married. We spent the whole day on the cloth: Grandma Zhou drew faint outlines of cherry blossoms on the fabric with a piece of charcoal, then we folded the cloth along the outlines, tying tiny knots to form the petals and larger loops for the flower centers. The dyeing process was slow, requiring three dips in the indigo tub to get the depth of color just right. When we finally hung it up to dry at sunset, the indigo petals against the white cloth looked delicate and lifelike, as if they were blooming in the golden light of the setting sun. Grandma Zhou touched the cloth gently, her fingers brushing the petals, saying that tie-dye is not just a craft, but a way to pass down the city's stories, the beauty of nature, and the love between generations. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:1076
            "messages": [{"role": "user", "content": "I spent a month in a small fishing village on the southern coast last winter, escaping the city's cold and hustle to immerse myself in a life tightly woven with the sea—simple yet brimming with warmth and vitality. The village clung to the curving shore like a cluster of seashells, its houses built from gray stone and dark coconut wood, their walls crisscrossed with salt stains left by years of sea wind, as if the ocean had kissed every inch of them. Fishing nets of varying sizes hung from the eaves to dry, their ropes frayed but sturdy, fluttering gently in the breeze like blue-gray clouds fallen to earth. A narrow stone path wound through the village, leading to an old pier where weathered wooden stakes jutted out of the water, their surfaces polished smooth by waves and time. Every morning, the village woke not to alarm clocks, but to the rhythmic crash of waves and the distant calls of seagulls—signals that the tide had receded, and the sea was ready to offer its gifts. As the first light of dawn painted the sky in soft pink, fishermen and their families streamed toward the beach, baskets slung over their arms and small iron rakes in hand, chattering loudly as they walked. I joined the family's daughter, Xiao Yu, a lively girl of sixteen with sun-kissed skin and a ponytail that bounced as she ran, on my first day of tide gathering. Step lightly, or you'll scare the clams away, she told me, taking my hand and leading me to a stretch of wet sand. She knelt down, pressing her palm gently into the sand, and said, Feel for the soft, bubbling spots—those are clams breathing. I followed her example, my fingers sinking into the cool sand, and after a few misses, I felt a faint squish under my palm. With Xiao Yu's help, I pried the sand open and pulled out a plump clam, its shell glistening with moisture. I let out a small cheer, and she laughed, her eyes crinkling like the waves. Catching crabs was trickier—Xiao Yu showed me how to spot their tiny claw prints in the sand, then approach slowly, pinching the crab's back shell firmly to avoid its sharp pincers. My first attempt ended with the crab scuttling away, spraying sand on my cheeks, but by the end of the morning, I'd caught three small ones, each tucked carefully into the basket. The beach was a hive of activity: elderly women knelt to pick sea snails from the rocks, their fingers nimble; young men dug for razor clams in deeper sand; children chased seagulls, their laughter mixing with the gurgle of the tide. Seagulls circled above, their cries sharp and clear, waiting for scraps of seafood that fell from the baskets. After tide gathering, the beach quieted as the fishermen prepared to set sail. The family's father, Uncle Wang, a stocky man with calloused hands and a weather-beaten face, invited me to join him on his small wooden boat one morning. The boat, named Hai Feng (Sea Breeze), had a hull polished smooth by years of use, and its deck was dotted with small holes where fishing tools hung. Uncle Wang helped me climb aboard, then handed me a life jacket. The sea is gentle today, but we must always respect it, he said, hoisting the white sail that billowed in the wind like a giant bird's wing. As the boat glided away from the shore, the village shrank into tiny dots, and the sea stretched out endlessly, its surface as calm as a blue silk quilt reflecting the cloud-dappled sky. Uncle Wang taught me to cast the net—holding the rope with one hand, swinging the net in a wide arc, and releasing it so it spread out like a flower before sinking into the water. Watch the water's color, he said, pointing to a patch of darker blue, that's where fish gather—they like the cooler, deeper water. He also showed me how to read the wind: a light northeast wind meant calm waves, while a sudden shift to the south warned of approaching rain. As we waited for the net, he told me stories of his life at sea—how he'd first gone fishing with his father at twelve, how a fierce storm once tossed his boat for hours, and how fellow fishermen had risked their lives to pull him to safety. The sea gives us food, but it can also take away, he said, his voice soft, so we never take more than we need, and we always look out for each other. When we hauled the net in, it was heavy with silver fish and plump shrimp, their scales glistening in the sun like scattered coins. Xiao Yu's mother, Aunt Mei, was waiting on the shore, and she immediately set to cleaning the seafood, her knife moving quickly to gut the fish and peel the shrimp, chatting with other women as they worked. The village had no fancy restaurants, but every household's kitchen was a treasure trove of seafood flavors. Aunt Mei cooked the day's catch with simple seasonings—steamed fish with slices of ginger and scallions to cut through the fishy smell, fried shrimp with minced garlic that filled the house with a fragrant aroma, and clam soup boiled with a handful of green onions, its broth fresh and sweet enough to make my eyes water. She told me the key to good seafood was freshness: The sea's gifts don't need fancy spices—you just have to cook them quickly to keep their natural flavor. In the afternoons, when the tide rose and covered the beach, the village slowed down. Men gathered under the big banyan tree at the village square to mend fishing nets, their fingers weaving through the ropes as they chatted about the day's catch. Women sat on their doorsteps, sorting seafood or mending clothes, while children ran wild on the stone path, chasing each other with shells they'd collected. I often joined Uncle Wang on the pier, sitting on a weathered wooden bench as he smoked a pipe and stared out at the sea. Sometimes we said nothing, just listening to the waves; other times, he told me about the village's history—how his grandfather had built the first stone house here, how the village had survived typhoons and lean years, and how the sea had always been their greatest reliance. A week into my stay, a small storm hit the village. Dark clouds rolled in from the sea, blocking out the sun, and strong winds howled through the lanes, slamming shutters and blowing sand across the ground. Heavy rain poured down, turning the stone path into a shallow stream. The fishermen couldn't go out to sea, so the entire village rallied together. The men carried wooden planks to reinforce the windows and doors of the older houses, hammering nails into the stone walls to secure them. The women hurried to move fishing nets and drying seafood indoors, then gathered at the village hall to prepare hot porridge and steamed buns for everyone. Xiao Yu and I helped carry buckets of rainwater away from the houses, our clothes soaked through, but our spirits high from the sense of unity. When the storm finally passed at dusk, the sky cleared to a brilliant blue, and a rainbow arched over the shore, its seven colors glowing against the sea. We rushed to the beach and found it strewn with beautiful shells—some spiral-shaped, some smooth and round—and starfish clinging to the rocks, their orange and purple bodies glistening with water. The children screamed with joy, picking up the shells and chasing each other along the shore, their laughter echoing as the sun dipped low, painting the sea golden. As my month in the village drew to a close, I felt a deep reluctance to leave. On my last day, Aunt Mei cooked a grand seafood feast—steamed lobster, braised squid, and a big pot of seafood hot pot, with every kind of shellfish and fish the sea had to offer. The neighbors dropped by one after another, bringing bottles of homemade rice wine and plates of sweet coconut cakes, all wanting to say goodbye. Uncle Wang pulled me aside and pressed a small conch shell into my hand, its surface smooth and cool. Hold it to your ear, and you'll hear the sea's voice, he said, his eyes warm. No matter where you are, this will bring you back to our village. Xiao Yu gave me a string of shell necklaces she'd made herself, each shell polished to a shine. When I walked to the pier to catch the ferry, the entire village came to see me off. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },        
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:1090
            "messages": [{"role": "user", "content": "Two years ago, my friend Lin and I packed up our city lives—with its endless meetings, honking traffic and gray-skied stress—and drove west to a remote mountain village, determined to open a small homestay. We'd both grown tired of the relentless hustle, craving a life rooted in nature's rhythm, and this village, tucked between lush green peaks with air so fresh it tasted of pine, felt like the perfect refuge. The homestay we built was a labor of love, crafted entirely from local gray stone and dark walnut wood, its walls chinked with clay that smelled of earth when it rained. We designed just three rooms, each named after a mountain flower—Azalea, Buttercup, Pear Blossom—decorated with handwoven wool carpets from the village's elderly weavers and paintings by a local farmer who painted scenes of terraced fields at sunrise. Every detail was intentional: the bed linens were linen dyed with natural indigo, the nightstands held mason jars filled with dried wild flowers, and the windows were left uncurtained so guests could wake to the sight of mist curling around the mountain slopes. The big courtyard at the center was our pride—we laid flagstones polished smooth by years of rain, set a heavy stone table and four wooden chairs under a gnarled pear tree, and planted a border of chrysanthemums that bloomed golden in autumn. A small stream gurgled through the village, its water so clear you could see the round pebbles and darting minnows at the bottom; we laid a narrow wooden bridge over a section near the homestay, where guests loved to sit and dip their feet on hot summer afternoons. Our guests were almost always city dwellers, their shoulders tight with stress when they arrived, their eyes glued to phones. But within a day or two, the mountain air and slow pace softened them—phones were set aside, smiles returned, and they'd wander the village with curious, relaxed steps. Every one of them left with a lighter heart, carrying not just photos, but memories of morning bird songs, the taste of fresh mountain tea, and the warmth of village conversations. Spring in the mountains was a feast for the senses. The slopes exploded with color: pink azaleas clung to the rocky cliffs, yellow buttercups dotted the meadows, and white pear blossoms drifted like snow from the trees lining the village path. We'd wake guests before dawn for hikes to the mountain top, where we'd wrap ourselves in blankets and watch as the sky shifted from deep indigo to soft pink, then fiery orange, until the sun crested the peaks and gilded the terraced fields below. Afterward, we'd take them to the terraced fields to help the villagers plant rice seedlings. The villagers, always warm and patient, showed guests how to bend their knees, cup the seedlings gently, and press them into the muddy water. At first, most guests stumbled, their clothes getting splattered with mud, but soon they laughed off the mess, competing to see who could plant the straightest row. We'd also hike to the wild tea groves on the mountainside, where guests plucked the tender top leaves under the guidance of Grandma Li, who'd been picking tea for sixty years. Back at the homestay, we'd roast the leaves over a low fire and brew fresh tea, its faint sweetness lingering on the tongue—a taste guests said they'd never find in city teashops. Summer brought cool mountain breezes, a welcome escape from the city's swelter. Every weekend, we'd set up a barbecue in the courtyard, stringing fairy lights between the pear tree branches that glowed softly as dusk fell. We sourced vegetables from Uncle Wang's field—crisp cucumber, juicy tomato, tender eggplant—and pork from Aunt Zhang's farm, where the pigs roamed free. Guests would gather around the grill, passing plates of food and sharing stories of their city lives and mountain adventures. After dinner, we'd lay out blankets on the courtyard floor, and everyone would lie back to stargaze. With no city lights to dim the sky, the stars blazed bright and close, like diamonds scattered across black velvet; we'd point out the Big Dipper and Orion, and listen as the stream gurgled and crickets chirped in the grass. One summer, a family of four stayed with us—parents worn out from corporate jobs, and two boys, eight and ten, who rarely looked up from their tablets. But within a day, the boys were chasing butterflies in the fields with the village kids, their tablets forgotten in their bags. They spent hours by the stream, catching small minnows in glass jars (which they always released at sunset) and building dams with stones. On their last day, the mother teared up as she told us: This is the first time I've seen my boys truly happy in years—no screens, just running and laughing. Autumn turned the mountains golden. Persimmon trees heavy with orange fruit lined the village path, their branches bending under the weight; rice in the terraced fields ripened to a deep yellow, waving in the wind like a sea of gold. We'd take guests to pick persimmons, providing ladders and baskets, and teach them to twist the fruit gently to avoid breaking the stems. The sweet juice would drip down their fingers, and they'd lick it off, grinning at the sticky sweetness. We also joined the villagers in harvesting rice—guests learned to swing sickles (carefully, under supervision) to cut the stalks, then tie them into bundles to dry in the sun. Every autumn, the village held a harvest festival, and we'd bring our guests to join in. The villagers set up long tables in the square, piling them high with sweet rice cakes steamed in bamboo leaves, tangy persimmon jam, and roasted chestnuts still warm from the fire. Old men played erhu and sang folk songs about the land, while women danced in circles, their colorful aprons swirling. Guests joined the dancing, clumsy at first but laughing as the villagers guided them, and everyone raised cups of homemade rice wine to toast the harvest. Winter brought quiet magic. Sometimes, snow would fall, covering the village in a soft white blanket—roof tiles, tree branches, and the stone path all dusted with snow. We'd light a cast-iron stove in the homestay's living room, filling the air with the warm smell of burning wood. Guests would curl up on the sofa with blankets, drinking hot cocoa topped with marshmallows, reading books from our small shelf or chatting with each other. We'd make dumplings together in the kitchen—rolling dough, filling them with pork and cabbage—and eat them hot, the steam fogging the windows as we watched snowflakes drift down outside. One winter, an elderly couple in their seventies stayed with us. They'd traveled all over China, they said, but nowhere had felt as peaceful as this village. Every morning, they'd walk hand in hand along the snow-dusted path, stopping to feed the village's stray cats, and every evening, they'd sit by the stove and tell us stories of their youth. On their last day, the husband said: We've been chasing ‘peace' for years, and we finally found it here—in the quiet, the kindness, and the way the mountain takes care of everyone. When we first opened the homestay, we'd worried constantly—would anyone find this remote village? Would they love it as much as we did? But the village's beauty and warmth drew more and more guests, and along the way, we made lifelong friends. The villagers became family: Uncle Wang brought us fresh vegetables every morning, Grandma Li taught us to make persimmon jam, and when the homestay's roof leaked during a heavy rain, half the village showed up with ladders and tarps to help fix it. They never asked for anything in return—just wanted to see us succeed, because they knew we loved their village as much as they did. This experience of running a homestay taught me that happiness isn't measured in bank accounts or career milestones. It's in sharing a cup of fresh tea with a guest who's just woken up to their first mountain sunrise. It's in watching city kids laugh as they chase fireflies. It's in dancing with villagers at harvest festivals, covered in rice chaff but full of joy. It's in slowing down to notice the mist on the mountains, the sound of the stream, and the warmth of kind people. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length: 1226
            "messages": [{"role": "user", "content": "Last year, I volunteered as a teacher in a primary school on the edge of the Tengger Desert in Ningxia, a place where yellow sand stretches as far as the eye can see, blending seamlessly with the sky at the horizon. The only splashes of green come from the small oases scattered like emeralds across the desert, where poplar trees stand tall and clear springs gurgle gently. The school is a simple one-story building with four classrooms, its walls once painted white but now faded to a pale beige by years of sandstorms, with faint streaks of sand clinging to the edges of the windows. The playground is just a patch of hard earth, compacted by countless small feet, with no swings or slides—only a few rough stone benches where students huddle during breaks, their laughter cutting through the dry desert air. There are fifty students in total, spanning grades one to six, most of whom are children of local farmers and herdsmen. Their faces are tanned a healthy bronze by the scorching desert sun, and their hands are often calloused from helping with farm work, but their eyes shine with an unquenchable curiosity and eagerness to learn. The school has only two local teachers, Mr. Ma and Ms. Zhang, who teach Chinese and math tirelessly. The volunteers and I are in charge of English, art and science—subjects the students have never been exposed to before, and the mere mention of these classes makes their eyes light up. When I first arrived, the dry desert air made my throat sore for days, and I struggled to sleep at night as the wind howled across the sand, carrying fine grains that pattered against the window of my small dormitory. The students were even shyer than I'd imagined, staring at me from behind their chipped wooden desks, their heads bowed slightly, and not daring to speak. Their clothes were often dusted with sand, and some wore worn-out shoes with frayed soles, but they always kept their notebooks neat, their handwriting small and earnest. To break the ice, I brought small stickers of animals and plants from the city, handing them out to anyone who dared to answer a question. It didn't take long for them to open up—one by one, they began to crowd around me during breaks, bringing me dried jujubes and wolfberries from their families' trees, pulling me to the edge of the schoolyard to show me how to distinguish camel tracks from sheep tracks, and telling me stories about the desert: how sandstorms sometimes cover the sky, turning day into night; how the oases are their most precious treasure, where they fetch water and wash clothes; how their fathers ride camels for hours to sell sheep in nearby towns. I taught them English, starting with simple words tied to their daily lives—desert, camel, tree, school, jujube—and using hand-drawn pictures and interactive games to make learning fun. I cut out cardboard shapes of camels and poplars, writing the English words on them, and had the students match the words to the pictures. During one class, I brought a handful of sand into the classroom, and we practiced saying yellow sand as we let the grains slip through our fingers. The students were quick learners, repeating the words loudly and competing eagerly to answer questions, their small voices filling the classroom even when sand blew through the open windows, dusting the blackboard and their notebooks. For art class, I let them paint what they loved most with the watercolor paints I'd brought. Their works were bold and vivid: bright golden yellows for the desert dunes at sunrise, deep sapphire blues for the cloudless sky, and fresh greens for the oases and the poplar trees. One little girl painted her family herding sheep by an oasis, with a rainbow arching over the sand—a scene she said she'd dreamed of, since rain in the desert is rare and precious. For science class, I focused on practical knowledge vital to their lives: how to save water, how to identify desert plants that can survive drought, and how to protect themselves during sandstorms. We collected rainwater in large plastic tanks behind the school, and I taught the students to filter the water with clean cloth before using it to water the small poplar saplings we'd planted in the schoolyard. One of my students, a little boy named A Li, left a deep impression on me. He was in grade five, tall and thin, with a quiet personality—he rarely raised his hand in class, but always sat straight, his eyes fixed on me, absorbing every word. After class, he'd often linger, asking me questions about desert plants and water conservation. I later learned that his family herds sheep in the desert, and he often helps his father herd the sheep after school, walking for hours under the hot sun, his feet sinking into the sand. One afternoon, he showed me a crumpled sketchbook filled with drawings of green deserts—poplar forests, lakes, and sheep grazing on grass. I want to be a scientist when I grow up, he said, his voice soft but firm, so I can find more water for the desert and plant more trees, making my hometown as green as the pictures. I was deeply touched by his dream, and spent extra time helping him with his studies every afternoon, giving him children's science books about deserts and telling him stories about scientists who had worked to green deserts. We even went to the nearby oasis together, observing the poplar trees and the way their roots stretched deep into the ground to find water, and A Li took careful notes in his sketchbook. Life in the desert is tough—water is scarce, and sandstorms hit unexpectedly. One afternoon in late autumn, dark clouds of sand rolled in from the horizon, blocking out the sun. The wind howled violently, carrying sand that stung our faces. We quickly closed the classroom windows, but the sand still seeped in through the gaps, covering the desks, chairs and notebooks. The students didn't panic, though—they followed Mr. Ma's instructions, covering their mouths and noses with their sleeves, and helped each other wipe the sand from their eyes. After the storm passed, the entire school was covered in a thick layer of sand. The students and teachers worked together to clean up: the older students swept the playground with brooms made of poplar branches, the younger ones wiped the desks with wet rags (using as little water as possible), and I helped clear the sand from the roof of the classroom. No one complained; their small faces were covered in dust, but their eyes were bright with determination. A month before I left, with the help of the local government and donations from the volunteer organization, we built a small well near the school. The villagers and students all joined in the effort: the men dug the well with shovels, the women brought water to quench everyone's thirst, and the older students carried small buckets of sand away from the construction site. When the first clear water gushed out of the well, the entire village erupted in cheers. The students jumped up and down, splashing a little water on each other (carefully, not wasting a drop), and the villagers sang folk songs, their voices loud and joyful. A Li filled a small bottle with well water and gave it to me, saying, Teacher, this is our desert spring. Take it with you, so you'll always remember us. On weekends, we volunteers often went to the students' homes, helping their families with farm work—picking jujubes, herding sheep, or mending fences—and learning about their daily lives. The villagers were warm and kind, always inviting us to stay for dinner. They cooked delicious meals: hand-pulled noodles with lamb soup, roasted lamb chops seasoned with local spices, and sweet jujube porridge. Around the fire pit in their earthen houses, they told us stories about the desert's past—how it was once greener, with more oases, and how their ancestors had passed down the tradition of protecting the land. They also talked about their hopes for the future: that their children could get a good education, that the desert would have more green, and that the well would bring them a better life. When my volunteer time ended and I had to leave, the students and villagers came to the school to see me off. The schoolyard was filled with people—students holding their paintings and small gifts, villagers carrying bags of dried fruits and hand-woven camel hair blankets. A Li gave me a small clay camel he'd made himself, its body smooth and warm, with the words Thank you, teacher written on its back in clumsy but earnest Chinese. He also gave me his sketchbook, saying, I'll keep drawing green deserts, and when I become a scientist, I'll send you a photo of the real one. The students lined up to hug me, their small arms tight around my waist, crying softly and begging me to come back. The villagers pressed a piece of camel hair felt into my hands, saying it would keep me warm in the city's winter. As I drove away, I rolled down the window, letting the dry desert wind blow against my face. I looked back at the school, which was getting smaller and smaller in the yellow desert, and at the students who were waving their hands frantically, their figures growing fainter until they could no longer be seen. The small clay camel sat on the passenger seat beside me, a tangible reminder of the time I'd spent in the desert. Please continue the novel based on the above plot with no less than 1200 words."}],
            "stream": True
        }
          
    ]
    
    start_time = time.time()
    results = []
    POST_DATA_COUNT = 25

    with concurrent.futures.ThreadPoolExecutor(max_workers = 4) as executor: 
        future_to_data = {}
        
        for d_index in range(POST_DATA_COUNT):
            headers = {
                "Content-Type": "application/json",
                "X-Request-Id": f"{''.join(random.choices('123456789', k=5))}",
            }
            future = executor.submit(fetch_post, url, headers, data[d_index % len(data)])
            future_to_data[future] = data[d_index % len(data)]
            time.sleep(0.01) 
    
    for future in concurrent.futures.as_completed(future_to_data):
        result = future.result()
        results.append(result)

        print(f"Status: {result['status']}, Preview: {result['text']}")
        try:
            assert result['status'] == 200
        except AssertionError as e:
            teardown_proxy_balance()
    end_time = time.time()
    print(f"take: {end_time - start_time:.2f} seconds")
    log_file = f"{CUR_DIR}/nginx_access_balance.log"
    num_logs = POST_DATA_COUNT
    print("\n=== verifying load balance ===")
    try:
        analyze_balance_earliest(log_file, num_logs, len(data))
    
    except Exception as e:
        teardown_proxy_balance()
        print(f"\n=== verifying fail: {e} ===")
        raise
    print("\n=== verifying pass ===")
    teardown_proxy_balance()

def analyze_balance_earliest(log_file, num_logs, num_data):
    if not os.path.exists(log_file):
        raise FileNotFoundError(f"log {log_file} does not exist")
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            logs = [line.strip() for line in f if line.strip()]
    except Exception as e:
        raise RuntimeError(f"failed to read log: {e}")
    
    if not logs:
        raise ValueError("empty log")
    parsed_logs = []
    for line in logs:
        try:
            data = parse_log_line(line) 
            if not data:
                continue
            parsed_logs.append({
                'prefill_idx': int(data['prefill_idx']),
                'decode_idx': int(data['decode_idx']),
                'promt_tks': int(data['promt_tks']),
                'decoded_tks': int(data['decoded_tks']),
                'rcved': float(data['rcved'])
            })
        except KeyError as e:
            print(f"lack of description: {e} (origin log: {line[:100]}...)")

    if not parsed_logs:
        raise ValueError("could not find log")
    
    recent_logs = parsed_logs[-num_logs:]
    recent_logs.sort(key=lambda x: x['rcved'])
    # pick static mapping for earliest algo
    recent_logs = recent_logs[: num_data]
    '''
    [NOTICE] idx depends on PREFILL_NUM
             probably report wrong for network fluctuation or any optimization on processing prompt length in future

    '''
    prefill_mapping = {167: 0, 273:1, 481: 2, 985: 3, 1076: 0, 1090:1, 1226: 2}
    decode_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    prompt_decode_min_idx = 3
    for req in recent_logs:
        val = prefill_mapping[req['promt_tks']]
        if isinstance(val, int):
            assert req['prefill_idx'] == val
        else:  # list
            assert req['prefill_idx'] in val
        if req['promt_tks'] == 167:
            prompt_decode_min_idx = req['decode_idx']
        decode_counts[req['decode_idx']] += 1

    assert decode_counts[prompt_decode_min_idx] == 2 

def test_chat_completions_with_proxy_apc(setup_teardown):
    proxy_port = find_free_port()
    ret = setup_proxy_apc(proxy_port)
    # wait proxy service ready
    time.sleep(5) 
    if not ret == 0:
        pytest.fail(f"Start proxy fail")
    url = f"http://127.0.0.1:{proxy_port}/v1/chat/completions"  

    data = [
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length: 200
            "messages": [{"role": "user", "content": "The autumn sun filtered through the ginkgo trees, casting golden patches on the park’s path as I set up my sketchbook on a stone bench. A light breeze carried the scent of chrysanthemums from the flower bed nearby, mixing with the faint earthy smell of fallen leaves. I picked up my pencil, aiming to capture the way the sunlight danced on the ginkgo leaves, their edges glowing like fire. A group of children ran by, laughing, their voices fading as they chased a butterfly. A sparrow hopped onto the bench beside me, tilting its head as if curious about my sketch. I paused, watching it flit to the ground to peck at a seed. When I turned back to my sketchbook, the light had softened, painting the scene in warmer hues. This quiet moment, with the sun on my face and the rustle of leaves in my ears, made me feel deeply at peace, as if time had slowed down just for me."}],
            "stream": True
        }, 
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:1135
            "messages": [{"role": "user", "content": "Hidden in the mist-shrouded mountains of southern China is a centuries-old town, where stone streets wind through tile-roofed houses and a clear stream flows beside every alley, its water gurgling over smooth pebbles. Last spring, I wandered into this town and was drawn to a small workshop at the end of a lane, where an elderly man sat by the door, weaving bamboo into delicate baskets. His hands, rough with age and scarred from years of work, moved nimbly, turning strips of bamboo into intricate patterns. This was Master Chen, the town's last remaining bamboo weaver, who had been practicing this craft for over sixty years. I stepped into the workshop, which was filled with bamboo products of all kinds—small baskets with floral patterns, round sieves for sifting rice, and delicate fans woven with bamboo strips as thin as hair. The air smelled of fresh bamboo and the faint scent of tung oil, which Master Chen used to preserve the products. He looked up and smiled, gesturing for me to sit down, and began to tell me about bamboo weaving. He said that every step of the craft requires patience: selecting bamboo at dawn when the moisture content is just right, peeling the outer layer with a sharp knife, boiling the strips to prevent moth damage, and then drying them in the shade for three days before weaving. Bamboo is alive, he said, running his hand over a stack of dried bamboo strips. You have to understand its texture, its flexibility, or it will break in your hands.Curious, I asked if he could teach me. Master Chen nodded, handing me a thick bamboo strip and a small knife. He showed me how to split the strip into thinner ones, his fingers guiding mine to avoid cutting too deep. At first, my hands trembled, and the strips kept breaking, but Master Chen never hurried me, saying that weaving is like life—you have to take it slow. Over the next two weeks, I visited his workshop every morning, learning to weave simple patterns first, then gradually moving on to more complex ones. I learned to feel the bamboo's texture, to adjust my strength according to its flexibility, and to let my hands move with the rhythm of the weaving. Master Chen would sit beside me, sipping tea and sharing stories about the town's past. He told me that once, every household in the town wove bamboo, and their products were sold in nearby cities. But as plastic and metal products became popular, fewer and fewer people bought bamboo items, and young people were unwilling to learn the tedious craft. One afternoon, a group of tourists walked into the workshop, attracted by the bamboo products. They picked up the baskets and fans, exclaiming at their delicacy, but when they heard the prices, most of them put them down and left. Master Chen didn't seem disappointed; he just shook his head and said, Bamboo weaving takes time. A small basket takes me two days to make, but a plastic one costs only a few yuan. Young people don't understand the value of handcrafted things. I noticed a young boy standing at the door, watching us weave. He was Master Chen's grandson, Xiao Ming, who lived in the city and came to visit during vacations. Master Chen told me that he had tried to teach Xiao Ming bamboo weaving, but the boy thought it was too boring and preferred playing video games. As the days passed, I grew more skilled at weaving, and Master Chen let me help him make a large bamboo basket for a local farmer. We worked together for three days, weaving from morning till dusk, and when we finished, the basket was sturdy yet beautiful, with a pattern of lotus flowers woven into the sides. The farmer came to pick it up, paying Master Chen and thanking him repeatedly, saying that bamboo baskets were better than plastic ones for carrying vegetables—they breathed and didn't rot. That day, Master Chen cooked a simple meal for me, and we sat in the workshop, eating and chatting as the sun set, painting the sky pink and orange. On my last day in the town, I went to the workshop early. Master Chen handed me a small bamboo fan he had woven specially for me, with my name woven into the bamboo strips in delicate characters. Take this, he said. It's a reminder that some things are worth preserving, even if the world is changing. I thanked him, feeling a lump in my throat. As I walked down the stone street, I looked back at the workshop, where Master Chen was sitting by the door, weaving again, his figure small but steady against the old house. Months later, I received a message from a friend who had visited the town. He told me that Xiao Ming had come back to live with Master Chen and was learning bamboo weaving seriously. He had also helped Master Chen open an online store, selling bamboo products to people all over the country. When I heard this, I smiled, knowing that Master Chen's craft would not be lost. This trip to the ancient town taught me that tradition is not something outdated; it is a treasure that connects us to our past. Master Chen's persistence reminded me that in a world of fast-paced change, there is beauty and value in slowing down, in doing things with care and dedication. Every bamboo product he made was not just an object, but a piece of art, a piece of history, and a piece of his heart."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:1135
            "messages": [{"role": "user", "content": "Hidden in the mist-shrouded mountains of southern China is a centuries-old town, where stone streets wind through tile-roofed houses and a clear stream flows beside every alley, its water gurgling over smooth pebbles. Last spring, I wandered into this town and was drawn to a small workshop at the end of a lane, where an elderly man sat by the door, weaving bamboo into delicate baskets. His hands, rough with age and scarred from years of work, moved nimbly, turning strips of bamboo into intricate patterns. This was Master Chen, the town's last remaining bamboo weaver, who had been practicing this craft for over sixty years. I stepped into the workshop, which was filled with bamboo products of all kinds—small baskets with floral patterns, round sieves for sifting rice, and delicate fans woven with bamboo strips as thin as hair. The air smelled of fresh bamboo and the faint scent of tung oil, which Master Chen used to preserve the products. He looked up and smiled, gesturing for me to sit down, and began to tell me about bamboo weaving. He said that every step of the craft requires patience: selecting bamboo at dawn when the moisture content is just right, peeling the outer layer with a sharp knife, boiling the strips to prevent moth damage, and then drying them in the shade for three days before weaving. Bamboo is alive, he said, running his hand over a stack of dried bamboo strips. You have to understand its texture, its flexibility, or it will break in your hands.Curious, I asked if he could teach me. Master Chen nodded, handing me a thick bamboo strip and a small knife. He showed me how to split the strip into thinner ones, his fingers guiding mine to avoid cutting too deep. At first, my hands trembled, and the strips kept breaking, but Master Chen never hurried me, saying that weaving is like life—you have to take it slow. Over the next two weeks, I visited his workshop every morning, learning to weave simple patterns first, then gradually moving on to more complex ones. I learned to feel the bamboo's texture, to adjust my strength according to its flexibility, and to let my hands move with the rhythm of the weaving. Master Chen would sit beside me, sipping tea and sharing stories about the town's past. He told me that once, every household in the town wove bamboo, and their products were sold in nearby cities. But as plastic and metal products became popular, fewer and fewer people bought bamboo items, and young people were unwilling to learn the tedious craft. One afternoon, a group of tourists walked into the workshop, attracted by the bamboo products. They picked up the baskets and fans, exclaiming at their delicacy, but when they heard the prices, most of them put them down and left. Master Chen didn't seem disappointed; he just shook his head and said, Bamboo weaving takes time. A small basket takes me two days to make, but a plastic one costs only a few yuan. Young people don't understand the value of handcrafted things. I noticed a young boy standing at the door, watching us weave. He was Master Chen's grandson, Xiao Ming, who lived in the city and came to visit during vacations. Master Chen told me that he had tried to teach Xiao Ming bamboo weaving, but the boy thought it was too boring and preferred playing video games. As the days passed, I grew more skilled at weaving, and Master Chen let me help him make a large bamboo basket for a local farmer. We worked together for three days, weaving from morning till dusk, and when we finished, the basket was sturdy yet beautiful, with a pattern of lotus flowers woven into the sides. The farmer came to pick it up, paying Master Chen and thanking him repeatedly, saying that bamboo baskets were better than plastic ones for carrying vegetables—they breathed and didn't rot. That day, Master Chen cooked a simple meal for me, and we sat in the workshop, eating and chatting as the sun set, painting the sky pink and orange. On my last day in the town, I went to the workshop early. Master Chen handed me a small bamboo fan he had woven specially for me, with my name woven into the bamboo strips in delicate characters. Take this, he said. It's a reminder that some things are worth preserving, even if the world is changing. I thanked him, feeling a lump in my throat. As I walked down the stone street, I looked back at the workshop, where Master Chen was sitting by the door, weaving again, his figure small but steady against the old house. Months later, I received a message from a friend who had visited the town. He told me that Xiao Ming had come back to live with Master Chen and was learning bamboo weaving seriously. He had also helped Master Chen open an online store, selling bamboo products to people all over the country. When I heard this, I smiled, knowing that Master Chen's craft would not be lost. This trip to the ancient town taught me that tradition is not something outdated; it is a treasure that connects us to our past. Master Chen's persistence reminded me that in a world of fast-paced change, there is beauty and value in slowing down, in doing things with care and dedication. Every bamboo product he made was not just an object, but a piece of art, a piece of history, and a piece of his heart."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:1135
            "messages": [{"role": "user", "content": "Hidden in the mist-shrouded mountains of southern China is a centuries-old town, where stone streets wind through tile-roofed houses and a clear stream flows beside every alley, its water gurgling over smooth pebbles. Last spring, I wandered into this town and was drawn to a small workshop at the end of a lane, where an elderly man sat by the door, weaving bamboo into delicate baskets. His hands, rough with age and scarred from years of work, moved nimbly, turning strips of bamboo into intricate patterns. This was Master Chen, the town's last remaining bamboo weaver, who had been practicing this craft for over sixty years. I stepped into the workshop, which was filled with bamboo products of all kinds—small baskets with floral patterns, round sieves for sifting rice, and delicate fans woven with bamboo strips as thin as hair. The air smelled of fresh bamboo and the faint scent of tung oil, which Master Chen used to preserve the products. He looked up and smiled, gesturing for me to sit down, and began to tell me about bamboo weaving. He said that every step of the craft requires patience: selecting bamboo at dawn when the moisture content is just right, peeling the outer layer with a sharp knife, boiling the strips to prevent moth damage, and then drying them in the shade for three days before weaving. Bamboo is alive, he said, running his hand over a stack of dried bamboo strips. You have to understand its texture, its flexibility, or it will break in your hands.Curious, I asked if he could teach me. Master Chen nodded, handing me a thick bamboo strip and a small knife. He showed me how to split the strip into thinner ones, his fingers guiding mine to avoid cutting too deep. At first, my hands trembled, and the strips kept breaking, but Master Chen never hurried me, saying that weaving is like life—you have to take it slow. Over the next two weeks, I visited his workshop every morning, learning to weave simple patterns first, then gradually moving on to more complex ones. I learned to feel the bamboo's texture, to adjust my strength according to its flexibility, and to let my hands move with the rhythm of the weaving. Master Chen would sit beside me, sipping tea and sharing stories about the town's past. He told me that once, every household in the town wove bamboo, and their products were sold in nearby cities. But as plastic and metal products became popular, fewer and fewer people bought bamboo items, and young people were unwilling to learn the tedious craft. One afternoon, a group of tourists walked into the workshop, attracted by the bamboo products. They picked up the baskets and fans, exclaiming at their delicacy, but when they heard the prices, most of them put them down and left. Master Chen didn't seem disappointed; he just shook his head and said, Bamboo weaving takes time. A small basket takes me two days to make, but a plastic one costs only a few yuan. Young people don't understand the value of handcrafted things. I noticed a young boy standing at the door, watching us weave. He was Master Chen's grandson, Xiao Ming, who lived in the city and came to visit during vacations. Master Chen told me that he had tried to teach Xiao Ming bamboo weaving, but the boy thought it was too boring and preferred playing video games. As the days passed, I grew more skilled at weaving, and Master Chen let me help him make a large bamboo basket for a local farmer. We worked together for three days, weaving from morning till dusk, and when we finished, the basket was sturdy yet beautiful, with a pattern of lotus flowers woven into the sides. The farmer came to pick it up, paying Master Chen and thanking him repeatedly, saying that bamboo baskets were better than plastic ones for carrying vegetables—they breathed and didn't rot. That day, Master Chen cooked a simple meal for me, and we sat in the workshop, eating and chatting as the sun set, painting the sky pink and orange. On my last day in the town, I went to the workshop early. Master Chen handed me a small bamboo fan he had woven specially for me, with my name woven into the bamboo strips in delicate characters. Take this, he said. It's a reminder that some things are worth preserving, even if the world is changing. I thanked him, feeling a lump in my throat. As I walked down the stone street, I looked back at the workshop, where Master Chen was sitting by the door, weaving again, his figure small but steady against the old house. Months later, I received a message from a friend who had visited the town. He told me that Xiao Ming had come back to live with Master Chen and was learning bamboo weaving seriously. He had also helped Master Chen open an online store, selling bamboo products to people all over the country. When I heard this, I smiled, knowing that Master Chen's craft would not be lost. This trip to the ancient town taught me that tradition is not something outdated; it is a treasure that connects us to our past. Master Chen's persistence reminded me that in a world of fast-paced change, there is beauty and value in slowing down, in doing things with care and dedication. Every bamboo product he made was not just an object, but a piece of art, a piece of history, and a piece of his heart."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length:1135
            "messages": [{"role": "user", "content": "Hidden in the mist-shrouded mountains of southern China is a centuries-old town, where stone streets wind through tile-roofed houses and a clear stream flows beside every alley, its water gurgling over smooth pebbles. Last spring, I wandered into this town and was drawn to a small workshop at the end of a lane, where an elderly man sat by the door, weaving bamboo into delicate baskets. His hands, rough with age and scarred from years of work, moved nimbly, turning strips of bamboo into intricate patterns. This was Master Chen, the town's last remaining bamboo weaver, who had been practicing this craft for over sixty years. I stepped into the workshop, which was filled with bamboo products of all kinds—small baskets with floral patterns, round sieves for sifting rice, and delicate fans woven with bamboo strips as thin as hair. The air smelled of fresh bamboo and the faint scent of tung oil, which Master Chen used to preserve the products. He looked up and smiled, gesturing for me to sit down, and began to tell me about bamboo weaving. He said that every step of the craft requires patience: selecting bamboo at dawn when the moisture content is just right, peeling the outer layer with a sharp knife, boiling the strips to prevent moth damage, and then drying them in the shade for three days before weaving. Bamboo is alive, he said, running his hand over a stack of dried bamboo strips. You have to understand its texture, its flexibility, or it will break in your hands.Curious, I asked if he could teach me. Master Chen nodded, handing me a thick bamboo strip and a small knife. He showed me how to split the strip into thinner ones, his fingers guiding mine to avoid cutting too deep. At first, my hands trembled, and the strips kept breaking, but Master Chen never hurried me, saying that weaving is like life—you have to take it slow. Over the next two weeks, I visited his workshop every morning, learning to weave simple patterns first, then gradually moving on to more complex ones. I learned to feel the bamboo's texture, to adjust my strength according to its flexibility, and to let my hands move with the rhythm of the weaving. Master Chen would sit beside me, sipping tea and sharing stories about the town's past. He told me that once, every household in the town wove bamboo, and their products were sold in nearby cities. But as plastic and metal products became popular, fewer and fewer people bought bamboo items, and young people were unwilling to learn the tedious craft. One afternoon, a group of tourists walked into the workshop, attracted by the bamboo products. They picked up the baskets and fans, exclaiming at their delicacy, but when they heard the prices, most of them put them down and left. Master Chen didn't seem disappointed; he just shook his head and said, Bamboo weaving takes time. A small basket takes me two days to make, but a plastic one costs only a few yuan. Young people don't understand the value of handcrafted things. I noticed a young boy standing at the door, watching us weave. He was Master Chen's grandson, Xiao Ming, who lived in the city and came to visit during vacations. Master Chen told me that he had tried to teach Xiao Ming bamboo weaving, but the boy thought it was too boring and preferred playing video games. As the days passed, I grew more skilled at weaving, and Master Chen let me help him make a large bamboo basket for a local farmer. We worked together for three days, weaving from morning till dusk, and when we finished, the basket was sturdy yet beautiful, with a pattern of lotus flowers woven into the sides. The farmer came to pick it up, paying Master Chen and thanking him repeatedly, saying that bamboo baskets were better than plastic ones for carrying vegetables—they breathed and didn't rot. That day, Master Chen cooked a simple meal for me, and we sat in the workshop, eating and chatting as the sun set, painting the sky pink and orange. On my last day in the town, I went to the workshop early. Master Chen handed me a small bamboo fan he had woven specially for me, with my name woven into the bamboo strips in delicate characters. Take this, he said. It's a reminder that some things are worth preserving, even if the world is changing. I thanked him, feeling a lump in my throat. As I walked down the stone street, I looked back at the workshop, where Master Chen was sitting by the door, weaving again, his figure small but steady against the old house. Months later, I received a message from a friend who had visited the town. He told me that Xiao Ming had come back to live with Master Chen and was learning bamboo weaving seriously. He had also helped Master Chen open an online store, selling bamboo products to people all over the country. When I heard this, I smiled, knowing that Master Chen's craft would not be lost. This trip to the ancient town taught me that tradition is not something outdated; it is a treasure that connects us to our past. Master Chen's persistence reminded me that in a world of fast-paced change, there is beauty and value in slowing down, in doing things with care and dedication. Every bamboo product he made was not just an object, but a piece of art, a piece of history, and a piece of his heart."}],
            "stream": True
        },
        {
            "model": "qwen",
            "temperature": 0,
            "max_tokens": 20,#prompt length: 200
            "messages": [{"role": "user", "content": "The autumn sun filtered through the ginkgo trees, casting golden patches on the park’s path as I set up my sketchbook on a stone bench. A light breeze carried the scent of chrysanthemums from the flower bed nearby, mixing with the faint earthy smell of fallen leaves. I picked up my pencil, aiming to capture the way the sunlight danced on the ginkgo leaves, their edges glowing like fire. A group of children ran by, laughing, their voices fading as they chased a butterfly. A sparrow hopped onto the bench beside me, tilting its head as if curious about my sketch. I paused, watching it flit to the ground to peck at a seed. When I turned back to my sketchbook, the light had softened, painting the scene in warmer hues. This quiet moment, with the sun on my face and the rustle of leaves in my ears, made me feel deeply at peace, as if time had slowed down just for me."}],
            "stream": True
        }
      
    ]
    start_time = time.time()
    results = []
    POST_DATA_COUNT = 6
    with concurrent.futures.ThreadPoolExecutor(max_workers = 4) as executor: 
        future_to_data = {}
        
        for d_index in range(POST_DATA_COUNT):
            headers = {
                "Content-Type": "application/json",
                "X-Request-Id": f"{'12345'}",                
            }
            future = executor.submit(fetch_post, url, headers, data[d_index % len(data)])
            future_to_data[future] = data[d_index % len(data)]
            time.sleep(0.05) 
    
    for future in concurrent.futures.as_completed(future_to_data):
        result = future.result()
        results.append(result)

        print(f"Status: {result['status']}, Preview: {result['text']}")
        try:
            assert result['status'] == 200
        except AssertionError as e:
            teardown_proxy_balance()

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} seconds")
    log_file = f"{CUR_DIR}/nginx_access_balance.log"
    num_logs = POST_DATA_COUNT
    print("\n=== verifying load balance ===")
    try:
        analyze_balance_apc(log_file, num_logs)
        
    except Exception as e:
        teardown_proxy_balance()
        print(f"\n=== verifying fail: {e} ===")
        raise
    print("\n=== verifying pass ===")
    teardown_proxy_balance()

def analyze_balance_apc(log_file, num_logs):
    if not os.path.exists(log_file):
        raise FileNotFoundError(f"log {log_file} does not exist")
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            logs = [line.strip() for line in f if line.strip()]
    except Exception as e:
        raise RuntimeError(f"failed to read log: {e}")
    
    if not logs:
        raise ValueError("empty log")
    parsed_logs = []
    for line in logs:
        try:
            data = parse_log_line(line) 
            if not data:
                continue
            parsed_logs.append({
                'prefill_idx': int(data['prefill_idx']),
                'decode_idx': int(data['decode_idx']),
                'promt_tks': int(data['promt_tks']),
                'rcved': float(data['rcved']),
                'prefill_max_match': int(data['prefill_max_match']),
                'decode_max_match': int(data['decode_max_match'])
            })
        except KeyError as e:
            print(f"lack of description: {e} (origin log: {line[:100]}...)")

    if not parsed_logs:
        raise ValueError("could not find log")
    
    recent_logs = parsed_logs[-num_logs:]
    recent_logs.sort(key=lambda x: x['rcved'])

    prefill_mapping = {1135:1, 231: 0}
    decode_mapping = {1135:0, 231:1}
    for req in recent_logs:
        val_p_mmch = req['prefill_max_match']
        val_d_mmch = req['decode_max_match']
        if val_p_mmch == val_d_mmch == 8 or val_p_mmch == val_d_mmch == 1:
            assert prefill_mapping[req['promt_tks']] == req['prefill_idx']
            assert decode_mapping[req['promt_tks']] == req['decode_idx']

def test_chat_completions_with_proxy_concurrent(setup_teardown):
    proxy_port = find_free_port()
    ret = setup_proxy_basic(proxy_port)
    if not ret == 0:
        pytest.fail(f"Start proxy fail")
    url = f"http://127.0.0.1:{proxy_port}/v1/chat/completions" 

    start_time = time.time()
    results = []
    POST_DATA_COUNT = 2000

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(PREFILL_NUM, 200)) as executor:
        futures = []
        data = [
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Mistveil Village is built on a mountain surrounded by eternal mist, and the villagers have the extraordinary ability to walk through mist and even control its flow—some use it to hide the village from outsiders, others use it to hunt by confusing prey, and some can create mist barriers to block wild beasts. Tom, a 12-year-old boy in the village, has never been able to control the mist. Whenever he tries to reach out to it, the mist disperses around him, as if repelling him. The other children mock him, calling him 'the Mist-Rejected' and excluding him from group activities. Tom often climbs to the top of a small hill outside the village, staring at the swirling mist and sighing. One evening, an old heron with white feathers lands beside him. The heron is said to have lived with the mist for hundreds of years and knows all its secrets. It tells Tom that he is not rejected by the mist; instead, his power is to see through the mist and perceive the true nature of things hidden by it—whether it's a hidden path, a trapped creature, or even a hidden danger. Tom doesn't believe it at first. The old heron asks him to look at the mist with all his concentration. When Tom does, the thick mist in front of him seems to become transparent. He sees a group of small animals trapped in a pit hidden by the mist, and he also sees the faint footprints of a wild bear approaching the village. Tom's heart beats with excitement. He has found his own power. Please continue this story, describing Tom's learning to use his power to see through the mist, the help he gives to the villagers (such as rescuing trapped animals, warning of wild beast attacks), the changes in the villagers' attitude towards him, the danger the village faces (such as a landslide hidden by thick mist that is about to bury the village), and how Tom uses his power to save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },    
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "The Village of Luminance lies on the edge of a glowing forest, where every villager possesses the ability to manipulate light—some can weave it into warm blankets, others can use it to illuminate dark paths, and a few even can condense it into defensive shields. Lila, an 11-year-old girl in the village, is the only one who cannot control light at all. No matter how many times the village elders teach her the basic spells, her hands never emit the slightest glow. The other children laugh at her, calling her 'the Dark Girl' and avoiding her whenever she approaches. Lila often hides in the hollow of an ancient oak tree at the village entrance, watching the others play with light and feeling lonely. One afternoon, a firefly with golden wings flies into the hollow and lands on her palm. The firefly is the guardian of the glowing forest, and it tells Lila that her power is not manipulating light, but communicating with the luminous creatures of the forest—fireflies, glowing mushrooms, light butterflies, and even the ancient light trees. At first, Lila is skeptical. The firefly asks her to calm her mind and feel the faint vibrations around her. When Lila does so, she suddenly hears a chorus of tiny voices—the fireflies are telling her that the forest's light core is fading, which will soon make the village lose its source of light. She also hears the glowing mushrooms warning that the path to the light core is blocked by a fallen boulder. Lila's eyes light up with excitement. She has finally found her own unique power. Please continue this story, describing Lila's process of learning to use her power to communicate with luminous creatures, the help she provides to the villagers (such as guiding lost villagers back, warning of the fading light), the changes in the villagers' attitude towards her, the danger the village faces (such as the sudden extinction of luminous creatures due to a dark mist), and how Lila uses her power to save the village and the glowing forest. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Glacierhaven Village is built near a large glacier, and the villagers can control ice and snow—some use it to make ice sculptures, others use it to store food, and a few can even create ice bridges to cross rivers. Ava, an 11-year-old girl in the village, cannot control any ice or snow. No matter how she tries to freeze water, it remains liquid. The other children tease her, calling her 'the Iceless Girl' and not letting her play in the snow. Ava often sits by the glacier, watching the ice sparkle in the sun and feeling sad. One afternoon, a penguin with black and white feathers waddles up to her. The penguin is the guardian of the glacier, and it tells Ava that her power is not controlling ice and snow, but communicating with the glacier's creatures—penguins, seals, arctic hares, and even the ice spirits. Ava is doubtful at first. The penguin asks her to put her hand on the glacier. When she does, she suddenly hears a series of voices—the seals are telling her that the glacier is melting faster than usual, and the ice spirits are warning that the melting ice will cause a flood soon. Ava's heart fills with excitement. She has finally found her own power. Please continue this story, describing Ava's process of learning to use her power to communicate with glacier creatures, the help she provides to the villagers (such as warning of the melting glacier, preparing for the flood), the changes in the villagers' attitude towards her, the danger the village faces (such as a massive iceberg breaking off and causing a huge flood that threatens the village), and how Ava uses her power to guide the villagers to safety. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Honeyglow Village is located near a large beehive, and the villagers can communicate with bees and collect honey easily—some use bees to pollinate crops, others use honey to make food, and a few can even use bee venom to heal certain diseases. Lucas, a 10-year-old boy in the village, is afraid of bees, and they never respond to his calls. Whenever he approaches the beehive, the bees buzz around him angrily. The other children laugh at him, calling him 'the Bee-Fearer' and excluding him from honey-collecting activities. Lucas often stands far away from the beehive, watching the others work with bees and feeling lonely. One morning, a queen bee with golden stripes flies to him and hovers in front of his face. The queen bee is the leader of the beehive, and it tells Lucas that his fear of bees is a sign of his special power—he can communicate with the plants that the bees rely on, and he can ensure that the plants bloom and provide enough nectar for the bees. Lucas is skeptical at first. The queen bee asks him to touch a nearby clover. When he does, he suddenly hears the clover's voice—it is telling him that it needs more sunlight and water to bloom. He also hears the other plants in the area whispering that a drought is coming, which will make them unable to produce nectar. Lucas is overjoyed. He has found his own power. Please continue this story, describing Lucas's process of learning to use his power to communicate with plants, the help he gives to the villagers (such as helping the plants grow, ensuring a steady supply of honey), the changes in the villagers' attitude towards him, the danger the village faces (such as the drought causing the bees to leave and the crops to fail), and how Lucas uses his power to help the plants survive the drought and keep the bees in the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Volcanovale Village is located at the foot of an active volcano, and the villagers can control the heat from the volcano—some use it to cook food, others use it to warm their houses in winter, and a few can even detect changes in the volcano's activity. Owen, a 12-year-old boy in the village, cannot feel any heat from the volcano. No matter how close he gets to the volcano's crater, he only feels cold. The other children mock him, calling him 'the Volcano Cold Boy' and excluding him from activities related to the volcano. Owen often sits on a rock far from the volcano, watching the smoke rise from the crater and feeling lonely. One day, a lizard with red scales crawls onto his hand. The lizard is the guardian of the volcano, and it tells Owen that his power is not controlling volcanic heat, but communicating with the volcano's spirits and predicting volcanic eruptions accurately. It says that his cold feeling is a protection from the volcano's extreme heat, allowing him to get closer to the volcano's core to listen to its warnings. Owen doesn't believe it at first. The lizard asks him to approach the volcano's crater slowly. When he does, he suddenly hears a deep rumbling voice—the volcano's spirit is telling him that a small eruption will happen soon, and a larger one is coming in a few weeks. Owen's eyes widen with excitement. He has found his own power. Please continue this story, describing Owen's learning to use his power to communicate with the volcano's spirit, the help he gives to the villagers (such as evacuating them before the small eruption, preparing for the large eruption), the changes in the villagers' attitude towards him, the danger the village faces (such as the large volcanic eruption triggering lava flows and ash clouds that threaten to bury the village), and how Owen uses his power to guide the villagers to a safe place. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Wavewhisper Village is located by the sea, and the villagers have the ability to communicate with seawater and control small waves—some use it to fish easily, others use it to guide ships back to the harbor, and some can calm the turbulent waves near the shore. Elsa, a 10-year-old girl in the village, cannot feel any connection with the seawater. No matter how long she stands by the beach, the seawater never responds to her calls. The other children tease her, calling her 'the Sea Stranger' and not letting her join their beach games. Elsa often sits on a rock by the shore, watching the waves gently lap against the shore and feeling sad. One morning, a sea turtle with a shell covered in patterns swims to the shore and stops in front of her. The sea turtle is the sage of the coastal waters, and it tells Elsa that her power is not communicating with seawater, but understanding the language of marine creatures—fish, dolphins, sea stars, and even the ancient sea turtles. Elsa is doubtful at first. The sea turtle asks her to close her eyes and listen to the sound of the waves. When she does, she suddenly hears a flurry of voices—the fish are telling her that a large school of fish is migrating away from the coast because of a sudden drop in water temperature, and the dolphins are warning that a strong tide is coming soon. Elsa is overjoyed. She has finally found her own special power. Please continue this story, describing Elsa's process of learning to use her power to communicate with marine creatures, the help she provides to the villagers (such as advising them to fish in other areas, warning of the strong tide), the changes in the villagers' attitude towards her, the danger the village faces (such as a tsunami triggered by an underwater earthquake), and how Elsa uses her power to save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Stoneheart Village is nestled in a valley full of rocks, and the villagers can merge with stone and control it—some can turn their arms into stone to lift heavy objects, others can create stone walls for defense, and a few can even make stone paths appear out of thin air. Jake, an 11-year-old boy in the village, has no ability to connect with stone. Whenever he touches a rock, it remains cold and unresponsive. The other children laugh at him, calling him 'the Soft Boy' and excluding him from stone-moving games. Jake often sits by a pile of smooth stones, stroking them and wondering why he is different. One afternoon, a small groundhog with brown fur pops out of a stone crevice and scurries to his side. The groundhog is the guardian of the valley's rocks, and it tells Jake that his power is not controlling stone, but communicating with the underground creatures—groundhogs, earthworms, ants, and even the ancient rock spirits. Jake doesn't believe it at first. The groundhog asks him to put his ear to the ground. When Jake does, he hears a series of faint sounds—the groundhogs are telling him that the underground soil is loosening, and the rock spirits are warning that a rockslide is about to happen on the mountain behind the village. Jake's eyes widen with excitement. He has found his own power. Please continue this story, describing Jake's learning to use his power to communicate with underground creatures, the help he gives to the villagers (such as warning of small rockslides, finding underground water sources), the changes in the villagers' attitude towards him, the danger the village faces (such as a massive rockslide combined with heavy rain), and how Jake uses his power to save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Windrider Village is located on a plateau where the wind never stops, and the villagers can ride the wind and control its direction—some use it to travel quickly between places, others use it to winnow grain, and a few can even create wind gusts to drive away predators. Mia, a 10-year-old girl in the village, cannot feel the wind's power at all. No matter how she spreads her arms, the wind never lifts her up or responds to her. The other children tease her, calling her 'the Windless Girl' and leaving her alone when they go wind-riding. Mia often sits on a grassy slope, watching the wind blow the grass and feeling lonely. One evening, a lark with brown and white feathers lands on the branch beside her. The lark is the messenger of the wind, and it tells Mia that her power is not riding the wind, but understanding the wind's messages—the stories it carries from distant places, the warnings of upcoming weather, and the cries for help from creatures in danger. Mia is skeptical at first. The lark asks her to close her eyes and let the wind blow over her face. When she does, she suddenly understands the wind's whispers—it is telling her that a sandstorm is coming from the distant desert, and it is also carrying the cry of a lost lamb from the other side of the plateau. Mia's heart fills with excitement. She has finally found her own power. Please continue this story, describing Mia's process of learning to use her power to understand the wind's messages, the help she provides to the villagers (such as rescuing the lost lamb, warning of the sandstorm), the changes in the villagers' attitude towards her, the danger the village faces (such as a super-strong sandstorm that threatens to bury the village), and how Mia uses her power to save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Featherwind Village is located in a valley where many birds live, and the villagers can communicate with birds and ask for their help—some use birds to send messages, others use them to find food, and a few can even ride large birds to travel. Noah, an 11-year-old boy in the village, cannot communicate with any birds. Whenever he tries to talk to a bird, it flies away immediately. The other children laugh at him, calling him 'the Bird-Rejected' and excluding him from bird-related activities. Noah often sits on a branch of a tall tree, watching the birds fly and feeling lonely. One afternoon, a sparrowhawk with brown feathers flies down and perches on the branch beside him. The sparrowhawk is the leader of the valley's birds, and it tells Noah that his power is not communicating with birds, but understanding the changes in the sky—he can predict the weather by observing the clouds, the wind, and the flight of birds, and he can also detect distant dangers approaching from the sky. Noah doesn't believe it at first. The sparrowhawk asks him to look up at the sky. When he does, he suddenly understands the meaning of the birds' chaotic flight—the sky is about to have a heavy hailstorm. He also notices the unusual movement of the clouds, which indicates that a group of bandits is approaching the village from the sky on large birds. Noah's heart beats with excitement. He has found his own power. Please continue this story, describing Noah's learning to use his power to understand sky changes, the help he gives to the villagers (such as warning of the hailstorm, preparing for the bandit attack), the changes in the villagers' attitude towards him, the danger the village faces (such as the bandits launching a large-scale attack with fireballs, threatening to burn down the village), and how Noah uses his power to lead the villagers to defend the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Bramblehold Village is surrounded by dense brambles, and the villagers can control brambles and use them for defense—some can make brambles grow quickly to form fences, others can use them to trap wild beasts, and a few can even make bramble thorns release a mild anesthetic. Sophia, a 10-year-old girl in the village, cannot control any brambles. No matter how she touches them, the brambles remain unchanged, and sometimes they even prick her. The other children tease her, calling her 'the Bramble-Hated' and not letting her play near the bramble fences. Sophia often sits outside the bramble fences, watching the others control brambles and feeling sad. One morning, a small hedgehog with spines covered in leaves crawls to her feet. The hedgehog is the guardian of the brambles, and it tells Sophia that her power is not controlling brambles, but communicating with the small mammals in the brambles—hedgehogs, rabbits, squirrels, and even the tiny shrews. Sophia is skeptical at first. The hedgehog asks her to stay quiet and listen. When she does, she suddenly hears a chorus of small voices—the rabbits are telling her that a fox has entered the brambles and is preying on them, and the squirrels are warning that the brambles are being eaten by a kind of caterpillar that will soon destroy the village's defense. Sophia is overjoyed. She has finally found her own special power. Please continue this story, describing Sophia's process of learning to use her power to communicate with small mammals, the help she provides to the villagers (such as driving away the fox, eliminating the caterpillars), the changes in the villagers' attitude towards her, the danger the village faces (such as a pack of wolves attacking the village after the brambles are destroyed), and how Sophia uses her power to gather the small mammals to help defend the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Floralwhisper Village is surrounded by a vast flower field, and the villagers have the ability to control flowers and use their pollen—some can make flowers bloom out of season, others can use pollen to heal minor injuries, and a few can even create flower barriers to repel insects. Leo, an 12-year-old boy in the village, cannot make any flower bloom for him. No matter how he cares for the flowers, they either wilt or remain unchanged. The other children mock him, calling him 'the Flower Killer' and not letting him play in the flower field. Leo often hides behind a large rose bush, watching the others play with flowers and feeling sad. One morning, a ladybug with red and black spots crawls onto his hand. The ladybug is the guardian of the flower field, and it tells Leo that his power is not controlling flowers, but communicating with the insects in the flower field—ladybugs, bees, butterflies, and even the tiny aphids. Leo doesn't believe it at first. The ladybug asks him to stay quiet and listen carefully. When he does, he suddenly hears a chorus of small voices—the bees are telling him that a group of harmful beetles is approaching the flower field, and the butterflies are warning that the flower field's water source is drying up. Leo is overjoyed. He has found his own special power. Please continue this story, describing Leo's learning to use his power to communicate with insects, the help he gives to the villagers (such as repelling harmful beetles, finding new water sources for the flower field), the changes in the villagers' attitude towards him, the danger the village faces (such as a plague of locusts that is about to devour the flower field and the village's food crops), and how Leo uses his power to save the village and the flower field. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Thunderpeak Village is built on the top of a mountain where thunder often rings, and the villagers can channel thunder and use its energy—some can use it to light fires, others can use it to temper tools, and a few can even release small thunderbolts to drive away wild beasts. Zoe, an 11-year-old girl in the village, is afraid of thunder and cannot channel any of its energy. Whenever thunder booms, she hides indoors, and no matter how the elders teach her, she cannot summon even a spark of thunder energy. The other children tease her, calling her 'the Coward of Thunder' and avoiding her. Zoe often sits by the window on rainy days, watching the lightning flash and feeling helpless. One stormy afternoon, a sparrow with black feathers flies into her window and perches on the sill. The sparrow is the messenger of the thunder gods, and it tells Zoe that her power is not channeling thunder, but predicting thunderstorms and understanding the warnings of the mountain. It says that her fear of thunder is actually her body's instinctive response to the danger contained in thunder. Zoe is doubtful at first. The sparrow asks her to feel the changes in the air before a thunderstorm. When she does, she suddenly feels a faint tingling in her skin, and she can clearly predict when the next lightning will strike and where it will hit. She also hears the mountain's faint groans, warning that the thunderstorms have loosened some rocks on the mountain. Zoe's eyes light up. She has finally found her own power. Please continue this story, describing Zoe's process of learning to use her power to predict thunderstorms and understand the mountain's warnings, the help she provides to the villagers (such as warning of dangerous lightning strikes, evacuating people before heavy thunderstorms), the changes in the villagers' attitude towards her, the danger the village faces (such as a massive thunderstorm triggering a flash flood and rockslides), and how Zoe uses her power to save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Moonlight Village is located in a forest that is bathed in moonlight all year round, and the villagers can absorb moonlight and turn it into energy—some use it to light their houses at night, others use it to enhance their physical strength, and a few can even heal diseases with moonlight energy. Ethan, a 10-year-old boy in the village, cannot absorb any moonlight energy. No matter how long he stands under the moonlight, he feels no warmth or energy flow. The other children laugh at him, calling him 'the Moonless Boy' and excluding him from moonlight ceremonies. Ethan often sits on a stone bench in the village square at night, watching the moonlight and feeling lonely. One night, a white owl with golden eyes flies down and lands beside him. The owl is the guardian of moonlight, and it tells Ethan that his power is not absorbing moonlight, but communicating with the creatures of the night—owls, bats, fireflies, and even the moon spirits. Ethan doesn't believe it at first. The owl asks him to look up at the moon and listen to the night sounds. When he does, he suddenly hears a series of soft voices—the bats are telling him that a group of poachers has entered the forest to catch rare night creatures, and the moon spirits are warning that the moonlight will be blocked by dark clouds for three days, which will make the village lose its energy source. Ethan is excited. He has found his own power. Please continue this story, describing Ethan's learning to use his power to communicate with night creatures, the help he gives to the villagers (such as driving away poachers, preparing for the moonlight shortage), the changes in the villagers' attitude towards him, the danger the village faces (such as the poachers setting fire to the forest to drive out creatures, threatening the village), and how Ethan uses his power to save the village and the night creatures. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Sunnydale Village is located on a plain where the sun shines brightly all year round, and the villagers can absorb sunlight and use it for various purposes—some use it to ripen crops quickly, others use it to dry food, and a few can even create sunlight shields to protect themselves from cold. Lily, an 11-year-old girl in the village, cannot absorb sunlight. No matter how she stands in the sun, her skin remains pale, and she cannot feel any warmth from the sun's energy. The other children tease her, calling her 'the Sunless Girl' and not letting her play in the sun. Lily often stays in the shade of a big tree, watching the others play in the sun and feeling sad. One noon, a golden butterfly flies to her and perches on her shoulder. The butterfly is the messenger of the sun, and it tells Lily that her power is not absorbing sunlight, but understanding the needs of plants—she can tell when crops need water, when they are infected by pests, and even how to help them grow better. Lily is skeptical at first. The butterfly asks her to touch a nearby wheat seedling. When she does, she suddenly feels the seedling's faint desire for water. She also hears the wheat fields whispering that they are being attacked by invisible pests. Lily's heart fills with excitement. She has finally found her own special power. Please continue this story, describing Lily's process of learning to use her power to understand plants' needs, the help she provides to the villagers (such as saving the wheat fields from pests, advising on irrigation times), the changes in the villagers' attitude towards her, the danger the village faces (such as a long drought that threatens to wither all crops), and how Lily uses her power to save the village's crops and ensure food security. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Shadowveil Village is located in a forest where shadows are dense, and the villagers can control shadows and move in them—some use shadows to hide themselves, others use them to grab small objects, and a few can even create shadow clones to confuse enemies. Ryan, a 12-year-old boy in the village, cannot control any shadows. Whenever he tries to touch a shadow, it slips away from his fingers. The other children mock him, calling him 'the Shadowless Boy' and excluding him from shadow games. Ryan often sits in the darkest corner of the village, watching the shadows dance and feeling lonely. One night, a black cat with green eyes walks up to him and rubs against his leg. The cat is the guardian of shadows, and it tells Ryan that his power is not controlling shadows, but seeing the memories hidden in shadows—every shadow carries the traces of what happened in that place. Ryan doesn't believe it at first. The cat asks him to stare at the shadow of an old tree. When he does, he suddenly sees images in the shadow—the tree being planted by the village's first elder, children playing under it decades ago, and a lost little girl crying beside it just a few days ago. Ryan is overjoyed. He has found his own power. Please continue this story, describing Ryan's learning to use his power to see memories in shadows, the help he gives to the villagers (such as finding the lost little girl, uncovering the truth about a stolen village artifact), the changes in the villagers' attitude towards him, the danger the village faces (such as a group of thieves using shadows to sneak into the village to steal the village's sacred relic), and how Ryan uses his power to stop the thieves and save the sacred relic. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Crystalcove Village is built beside a lake with crystal-clear water, and the villagers can control water crystals formed from the lake water—some use them to make beautiful ornaments, others use them to store water, and a few can even use them to reflect light to signal for help. Chloe, a 10-year-old girl in the village, cannot form any water crystals. No matter how she dips her hands into the lake, the water never condenses into crystals. The other children tease her, calling her 'the Crystalless Girl' and not letting her play by the lake. Chloe often sits on the lake shore, skipping stones and feeling sad. One morning, a small frog with green skin jumps onto her lap. The frog is the guardian of the lake, and it tells Chloe that her power is not forming water crystals, but communicating with the lake's creatures—fish, frogs, turtles, and even the water spirits. Chloe is doubtful at first. The frog asks her to put her hand into the lake and stay quiet. When she does, she suddenly hears a series of voices—the fish are telling her that the lake's water is being polluted by something upstream, and the water spirits are warning that the lake will soon become cloudy and undrinkable. Chloe's eyes light up. She has finally found her own power. Please continue this story, describing Chloe's process of learning to use her power to communicate with lake creatures, the help she provides to the villagers (such as finding the source of pollution, cleaning the lake water), the changes in the villagers' attitude towards her, the danger the village faces (such as a large amount of toxic waste being dumped into the lake, threatening the villagers' drinking water and food sources), and how Chloe uses her power to stop the pollution and save the lake and the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },       
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Emberwood Village is built in a forest where the trees have glowing embers on their branches, and the villagers can collect these embers and use them for light and heat—some use them to light their houses, others use them to cook, and a few can even use them to ward off cold spirits. Maya, an 11-year-old girl in the village, cannot collect any embers. Whenever she tries to touch an ember, it goes out immediately. The other children tease her, calling her 'the Ember-Extinguisher' and not letting her near the glowing trees. Maya often sits under a non-glowing tree, watching the embers flicker and feeling sad. One evening, a firefly with glowing red wings flies to her. The firefly is the guardian of the ember trees, and it tells Maya that her power is not collecting embers, but communicating with the cold spirits in the forest and calming them down. It says that the embers go out around her because her power balances the heat of the embers, making the cold spirits less aggressive. Maya is doubtful at first. The firefly asks her to walk into the deeper part of the forest where the cold spirits are most active. When she does, she suddenly hears faint whimpering sounds—the cold spirits are telling her that their home is being destroyed by the excessive heat of the embers, and they are forced to attack the village. Maya's eyes light up. She has finally found her own power. Please continue this story, describing Maya's process of learning to use her power to communicate with cold spirits, the help she provides to the villagers (such as calming the cold spirits, preventing them from attacking the village), the changes in the villagers' attitude towards her, the danger the village faces (such as a group of enraged cold spirits launching a large-scale attack to put out all the embers), and how Maya uses her power to mediate between the villagers and the cold spirits and save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Coralreef Village is built on a small island surrounded by coral reefs, and the villagers can control coral and use it to build houses and defend the island—some use coral to make strong walls, others use it to trap fish for food, and a few can even make coral grow to block incoming ships. Jack, a 12-year-old boy in the village, cannot control any coral. No matter how he touches the coral reefs, they remain unchanged. The other children mock him, calling him 'the Coralless Boy' and excluding him from island defense activities. Jack often sits on the beach, watching the coral reefs and feeling lonely. One morning, a seahorse with purple scales swims to the shore and stops in front of him. The seahorse is the guardian of the coral reefs, and it tells Jack that his power is not controlling coral, but communicating with the creatures living in the coral reefs—seahorses, clownfish, crabs, and even the coral spirits. Jack doesn't believe it at first. The seahorse asks him to put his hand into the water near the coral reef. When he does, he suddenly hears a series of voices—the clownfish are telling him that a large ship is about to sail into the coral reefs and destroy them, and the coral spirits are warning that the destruction of the reefs will leave the island unprotected from storms. Jack is excited. He has found his own power. Please continue this story, describing Jack's learning to use his power to communicate with coral reef creatures, the help he gives to the villagers (such as warning them of the incoming ship, protecting the coral reefs), the changes in the villagers' attitude towards him, the danger the village faces (such as a hurricane approaching the island after the coral reefs are damaged), and how Jack uses his power to guide the villagers to repair the coral reefs and protect the island from the hurricane. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Duststorm Village is located in a desert oasis, and the villagers can control sand and use it to protect the oasis—some use sand to make barriers around the oasis, others use it to filter water, and a few can even create sandstorms to drive away desert bandits. Emma, a 10-year-old girl in the village, cannot control any sand. Whenever she tries to pick up sand, it slips through her fingers. The other children tease her, calling her 'the Sandless Girl' and not letting her play in the sand. Emma often sits by the oasis's spring, watching the sand dunes and feeling sad. One afternoon, a desert fox with golden fur walks up to her. The fox is the guardian of the oasis, and it tells Emma that her power is not controlling sand, but communicating with the desert's water spirits and finding hidden water sources. It says that her inability to hold sand is because her power is connected to water, which is the opposite of sand. Emma is skeptical at first. The fox asks her to close her eyes and feel the ground under her feet. When she does, she suddenly feels a faint vibration—the water spirits are telling her that the oasis's spring is drying up, and there is a hidden underground river not far from the village. Emma's heart fills with excitement. She has finally found her own special power. Please continue this story, describing Emma's process of learning to use her power to communicate with water spirits, the help she provides to the villagers (such as finding the hidden underground river, saving the oasis's spring), the changes in the villagers' attitude towards her, the danger the village faces (such as a severe sandstorm combined with the drying up of the spring, threatening to make the oasis disappear), and how Emma uses her power to guide the villagers to tap the underground river and save the oasis. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Starfall Village is located on a mountain where shooting stars often fall, and the villagers can collect stardust from the shooting stars and use it to enhance their abilities—some use it to make their strength stronger, others use it to improve their speed, and a few can even use it to heal serious injuries. Liam, an 11-year-old boy in the village, cannot collect any stardust. Whenever a shooting star falls, the stardust passes right through his hands. The other children laugh at him, calling him 'the Stardustless Boy' and excluding him from stardust-collecting activities. Liam often sits on the mountain top, watching the shooting stars and feeling lonely. One night, a shooting star falls near him and turns into a small glowing creature. The creature is a star spirit, and it tells Liam that his power is not collecting stardust, but communicating with the stars and understanding their predictions—he can tell the village's future by observing the stars' positions and movements. Liam doesn't believe it at first. The star spirit asks him to look up at the stars. When he does, he suddenly understands the pattern of the stars—they are predicting that a meteor shower will hit the village soon, and there is also a sign that a rare medicinal herb that can cure the village elder's illness is growing on the other side of the mountain. Liam is overjoyed. He has found his own power. Please continue this story, describing Liam's learning to use his power to communicate with the stars, the help he gives to the villagers (such as finding the medicinal herb, warning of the meteor shower), the changes in the villagers' attitude towards him, the danger the village faces (such as the meteor shower causing fires and destroying houses), and how Liam uses his power to guide the villagers to avoid the meteor shower's impact and put out the fires. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Mushroomglade Village is built in a forest full of giant mushrooms, and the villagers can control the growth of mushrooms—some use them to build houses, others use them to make food, and a few can even use mushroom spores to put enemies to sleep. Zoe, a 10-year-old girl in the village, cannot make any mushrooms grow. No matter how she cares for the mushroom spores, they never germinate. The other children tease her, calling her 'the Mushroomless Girl' and not letting her play in the mushroom forest. Zoe often sits under a giant mushroom cap, watching the others tend to the mushrooms and feeling sad. One morning, a snail with a shell covered in mushroom patterns crawls onto her hand. The snail is the guardian of the mushroom forest, and it tells Zoe that her power is not controlling mushrooms, but communicating with the fungi and bacteria in the soil that help mushrooms grow. She can tell when the soil is lacking nutrients and help improve it to promote mushroom growth. Zoe is doubtful at first. The snail asks her to touch the soil under a giant mushroom. When she does, she suddenly hears a series of tiny voices—the fungi are telling her that the soil is lacking nitrogen, and the bacteria are warning that a harmful mold is spreading in the soil, which will kill the mushrooms. Zoe's eyes light up. She has finally found her own power. Please continue this story, describing Zoe's process of learning to use her power to communicate with soil fungi and bacteria, the help she provides to the villagers (such as improving the soil, eliminating the harmful mold), the changes in the villagers' attitude towards her, the danger the village faces (such as the harmful mold spreading rapidly and threatening to destroy all the mushrooms in the forest), and how Zoe uses her power to stop the mold and save the mushroom forest and the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Waterfall Village is built beside a large waterfall, and the villagers can control the flow of the waterfall and use its energy—some use it to turn watermills, others use it to generate power, and a few can even jump through the waterfall to reach a hidden cave. Ethan, a 12-year-old boy in the village, cannot control the waterfall's flow. Whenever he tries to touch the waterfall, the water pushes him away. The other children mock him, calling him 'the Waterfall-Rejected' and excluding him from activities near the waterfall. Ethan often sits on a rock beside the waterfall, listening to the water's roar and feeling lonely. One afternoon, a water snake with silver scales swims up to the shore and stops in front of him. The snake is the guardian of the waterfall, and it tells Ethan that his power is not controlling the waterfall's flow, but understanding the water's memory—he can see the images of what has happened in the waterfall's waters over the years. Ethan doesn't believe it at first. The snake asks him to stare at the waterfall's water. When he does, he suddenly sees images in the water—the village being built beside the waterfall, a group of travelers getting lost and being saved by the villagers, and a hidden treasure hidden behind the waterfall by the village's ancestors. He also sees a warning in the water's memory: the waterfall's rocks are loosening, and it will collapse soon. Ethan is excited. He has found his own power. Please continue this story, describing Ethan's learning to use his power to see the water's memory, the help he gives to the villagers (such as finding the hidden treasure, warning of the waterfall's collapse), the changes in the villagers' attitude towards him, the danger the village faces (such as the waterfall collapsing and causing a flood that threatens to destroy the village), and how Ethan uses his power to guide the villagers to reinforce the waterfall's rocks and evacuate to a safe place. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Sunflower Village is located in a field full of sunflowers that always face the sun, and the villagers can use the sunflowers' energy to enhance their mood and strength—some use it to stay happy even in difficult times, others use it to work longer hours, and a few can even use it to heal emotional wounds. Mia, an 11-year-old girl in the village, cannot feel any energy from the sunflowers. No matter how she stands among them, she remains sad and tired. The other children tease her, calling her 'the Sunflowerless Girl' and not letting her play in the sunflower field. Mia often sits at the edge of the field, watching the sunflowers turn towards the sun and feeling lonely. One morning, a ladybug with orange spots crawls onto her shoulder. The ladybug is the guardian of the sunflower field, and it tells Mia that her power is not absorbing the sunflowers' energy, but communicating with the sun's rays and guiding the sunflowers to grow better. She can tell when the sunflowers need more sunlight and help them adjust their direction to absorb more energy. Mia is skeptical at first. The ladybug asks her to touch a sunflower that is wilting. When she does, she suddenly hears the sunflower's voice—it is telling her that it cannot get enough sunlight because it is blocked by a tall tree. She also hears the other sunflowers whispering that a group of birds is going to eat their seeds soon. Mia's heart fills with excitement. She has finally found her own special power. Please continue this story, describing Mia's process of learning to use her power to communicate with the sun's rays and sunflowers, the help she provides to the villagers (such as moving the blocking tree, driving away the birds), the changes in the villagers' attitude towards her, the danger the village faces (such as a long period of cloudy weather that makes the sunflowers wilt, depriving the villagers of their energy source), and how Mia uses her power to guide the sunflowers to absorb the little sunlight available and help them survive until the sun comes out again. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Cave dweller Village is built inside a large cave, and the villagers can see in the dark and control the glow of cave crystals—some use it to find their way in the cave, others use it to light up the village, and a few can even use the crystals to detect hidden passages. Ryan, a 10-year-old boy in the village, cannot see in the dark and cannot control the cave crystals. Whenever he enters the dark part of the cave, he has to feel his way around, and the crystals never glow for him. The other children laugh at him, calling him 'the Cave Blind Boy' and excluding him from cave exploration activities. Ryan often stays in the lit part of the cave, watching the others explore the dark passages and feeling sad. One evening, a bat with large ears flies to him and perches on his hand. The bat is the guardian of the cave, and it tells Ryan that his power is not seeing in the dark or controlling crystals, but communicating with the cave's creatures—bats, spiders, mice, and even the cave spirits. He can use their eyes and ears to 'see' and 'hear' in the dark. Ryan doesn't believe it at first. The bat asks him to close his eyes and let the cave's creatures guide him. When he does, he suddenly feels as if he can see the entire cave through the bats' eyes—he sees a hidden passage that leads to a underground spring, and he also sees a group of poisonous snakes approaching the village from the dark part of the cave. Ryan is overjoyed. He has found his own power. Please continue this story, describing Ryan's learning to use his power to communicate with cave creatures, the help he gives to the villagers (such as finding the underground spring, warning of the poisonous snakes), the changes in the villagers' attitude towards him, the danger the village faces (such as the cave's ceiling collapsing in the dark part, threatening to block the village's exit), and how Ryan uses his power to guide the villagers to find a new exit and avoid the collapse. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "In a village called Shapeshifter Village, located deep in the forest, people have a special ability—they can turn into animals at will. Each person has their own unique animal form: some can turn into eagles, some can turn into wolves, some can turn into deer. The villagers use this ability to hunt, gather food, and protect the village. Sam is a 10-year-old boy who lives in this village. But he is different from the other villagers—he cannot turn into any animal. No matter how hard he tries, he can't change his form. Because of this, Sam is teased by the other children. They call him 'a freak who can't shapeshift', and they never let him play with them. Sam is very sad. He often sits alone by the river, watching the other children turn into animals and run freely in the forest. One day, when Sam is sitting by the river, an old fox with gray fur comes to him. The old fox is the oldest creature in the forest, and it is said that it knows all the secrets of the forest. The old fox tells Sam that he is not a freak. His power is not to turn into an animal, but to understand the language of the forest. He can communicate with the trees, the flowers, the birds, and the beasts. Sam doesn't believe the old fox at first. But the old fox asks him to close his eyes and listen carefully. Sam does as the old fox says. He hears the sound of the wind blowing through the leaves, and he suddenly understands what the trees are saying—they are talking about the upcoming storm. He also hears the birds singing, and he knows that they are warning the other animals to take shelter. Sam is very excited. He finally finds his own power. Please continue this story, describing Sam's learning to use his power to understand the forest's language, the help he gives to the villagers (such as predicting the storm, finding the missing children), the changes in the villagers' attitude towards him, the danger that the village faces (such as a big flood), and how Sam uses his power to save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Captain Morgan is a 50-year-old sailor who has sailed the seven seas for 20 years. He has experienced countless storms and dangers, and he has many stories about the sea. Now, he is planning to retire after his last voyage. His last voyage is to transport a batch of goods from Europe to America. The journey is smooth at first, but when the ship is passing through a remote sea area, they encounter a sudden storm. The wind is howling, the waves are towering, and the ship is shaking violently. Just when Captain Morgan thinks that all is lost, he sees a mermaid with long golden hair and a blue tail appearing on the surface of the sea. The mermaid swims to the side of the ship and says to Captain Morgan in a clear voice: 'I can help you get out of the storm, and I can also give you a map to a treasure that can make you immortal. But the map has a warning: the treasure is guarded by the sea itself, and it will test your soul. If you fail the test, you will lose everything, including your life.' Captain Morgan is shocked. He has heard stories about mermaids and sea treasures, but he has never believed them. Now, facing the choice between life and death, and the temptation of immortality, Captain Morgan is very tangled. He knows that immortality is something that many people dream of, but he also knows that there must be a huge risk behind it. After thinking for a long time, Captain Morgan decides to accept the mermaid's offer. He wants to see what the treasure that can make people immortal looks like, and he also wants to challenge the test of the sea. Please continue this adventure story, describing how the mermaid helps the ship get out of the storm, the content of the treasure map, the journey of Captain Morgan and his crew to find the treasure, the tests that the sea gives them (such as facing their own desires, making difficult choices), the truth about the immortal treasure, and Captain Morgan's final choice. The word count should be no less than 1200 words."}],
                "stream": True
            },            
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Ms. Grey is a 38-year-old detective who is known for her sharp mind and careful observation. She has solved many difficult cases. Recently, she was assigned to investigate a series of strange thefts in the city. The strange thing about these thefts is that the thieves did not steal valuable things like money, jewelry, or antiques. The only thing they stole from each victim's house was a single teacup. The teacups stolen were of different styles and prices—some were ordinary daily-use teacups, some were expensive porcelain teacups. The victims had nothing in common, and they didn't know each other. Ms. Grey checked the surveillance cameras at the crime scenes, but the thieves were very clever and avoided all the cameras. She also interviewed the victims, but she didn't get any useful clues. Just when the investigation was at a standstill, Ms. Grey found a clue in the latest theft case: a small piece of blue cloth was left at the scene. Through the analysis of the cloth, Ms. Grey found that it came from an old cottage on the edge of the city. The cottage was inhabited by an old woman named Mrs. Bennett. Ms. Grey went to the cottage to investigate. Mrs. Bennett was a kind-looking old woman with white hair. When Ms. Grey asked her about the thefts, Mrs. Bennett admitted that she was the one who stole the teacups. She said that she was a collector of 'memories stored in teacups'. Every teacup carries the memories of its owner—happy memories, sad memories, warm memories. She steals the teacups because she wants to collect these memories. Ms. Grey was very confused. She didn't believe that teacups could store memories. Please continue this mystery story, describing Ms. Grey's investigation of Mrs. Bennett, the process of Mrs. Bennett proving that teacups can store memories, the reason why Mrs. Bennett collects memory teacups (a sad past related to her family), and the choice Ms. Grey has to make between arresting Mrs. Bennett and understanding her behavior. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "A group of four friends—Jake, Lily, Tom, and Emma—are all 19-year-old college students. During the summer vacation, they decide to go camping in the Whispering Forest, a famous forest on the outskirts of the city. The Whispering Forest is beautiful, with tall trees, clear streams, and colorful wild flowers. But it is also full of legends. The most famous legend is about the 'Whispering Woodsman', a mysterious creature that lives in the depths of the forest. It is said that the Whispering Woodsman can grant any wish to people, but in return, he will take something precious from the wisher. The four friends have heard this legend, but they don't believe it. They think it's just a story made up to scare people. On the first night of camping, they sit around the campfire, chatting and laughing. When talking about the legend of the Whispering Woodsman, Jake, who is greedy for money, jokes that he wants to wish for wealth. He says that he doesn't care about the so-called 'precious things' that the Woodsman will take. The other three friends laugh at him, thinking that he is daydreaming. But the next morning, Jake wakes up to find a large bag of gold coins next to his tent. He is very excited, thinking that it's a prank by his friends. But when he looks for his beloved dog, Max, who has been following him all the time, he finds that Max is gone. Jake is very anxious. He asks his friends if they have seen Max, but none of them have. At this moment, he remembers the legend of the Whispering Woodsman. He realizes that the gold coins are the wish granted by the Woodsman, and Max is the precious thing that the Woodsman has taken. Jake is very regretful. He cries and says that he doesn't want the gold coins anymore, he just wants Max back. Please continue this story, describing the friends' reaction to Jake's experience, their decision to help Jake find Max and the Whispering Woodsman, the dangers they encounter in the depths of the forest, the encounter with the Whispering Woodsman, the test that the Woodsman gives them, and whether Jake can get Max back. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Ms. Evans is a 32-year-old primary school teacher. She is kind and patient, and she cares about every student. Ben is one of her students, a 9-year-old boy who is very quiet. He never talks to his classmates, and he always sits in the corner of the classroom. Ms. Evans notices that Ben is very lonely, and she tries to talk to him many times, but Ben always only answers with a few words. One day, during an art class, Ms. Evans asks the students to draw a picture of 'the place where you feel the most at home'. The other students draw their own houses, parks, or grandparents' homes. But Ben draws the same picture as he always does: a small house with a red door, a garden full of sunflowers in front of the house, and a woman with long hair standing in the doorway. Ms. Evans is very curious. She walks up to Ben and asks him: 'Ben, is this your home?' Ben shakes his head and says: 'No, I've never seen this house, but I feel like I belong there.' Ms. Evans is even more confused. She asks Ben if he knows the woman in the picture. Ben says: 'I don't know her name, but I feel that she is very kind to me.' After class, Ms. Evans calls Ben's parents. Ben's parents tell her that Ben was adopted by them when he was 1 year old. They don't know anything about Ben's biological parents or his past. Ms. Evans decides to help Ben find the truth about the house and the woman in his picture. She believes that this picture is related to Ben's biological family. Please create a story based on this setting, describing Ms. Evans' investigation process, the clues she finds (such as the location of the house with the red door), the difficulties she faces, the encounter between Ben and his biological family, and the changes that happen to Ben after finding his roots. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "A team of archaeologists led by Dr. Sophia Carter, a famous archaeologist specializing in ancient Egyptian civilization, came to the Sahara Desert to explore a newly discovered ancient tomb. The tomb was buried deep in the desert, and it took the team a month to dig it out. When they entered the main tomb, they saw a stone tablet standing in the center of the tomb, with an inscription carved on it. After careful translation, Dr. Carter and her team found that the inscription read: 'He who disturbs my rest shall be cursed to relive the same day forever.' The other members of the team were very scared after reading the inscription, but Dr. Carter laughed it off. She had been engaged in archaeology for 20 years and had seen many such superstitious inscriptions. She thought it was just a way for the ancient Egyptians to protect their tombs. The team continued to explore the tomb and found many precious cultural relics, including golden masks, stone statues, and scrolls. They worked until late at night, and then set up tents outside the tomb to rest. The next morning, Dr. Carter was woken up by the sound of her assistant knocking on the tent. She opened her eyes and found that the scene in front of her was exactly the same as yesterday morning: the same desert scenery, the same tent, and her assistant was wearing the same clothes and saying the same words as yesterday. Dr. Carter thought it was a coincidence, but as the day went on, she found that everything was repeating the events of yesterday—from the team's breakfast to the process of exploring the tomb, and even the words spoken by each team member were exactly the same. She finally realized that the curse on the stone tablet was real, and she and her team were trapped in a time loop, reliving the same day forever. Please continue this story, describing Dr. Carter's shock and panic, the team's reaction when they learn about the curse, the methods they try to break the time loop, the clues they find in the tomb to lift the curse, and whether they can finally escape the endless cycle. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Clara is a 28-year-old woman who runs a small second-hand bookstore in a quiet street of a big city. The bookstore is her favorite place. She loves the smell of old books and the stories behind each book. Every day, she spends her time sorting out books, chatting with customers, and reading. One rainy afternoon, a mysterious customer came to the bookstore. He was wearing a black hat and a long coat, and his face was hidden in the shadow of the hat. He walked around the bookstore for a while, then put a book on the counter and left without saying a word, not even asking for change. Clara was very confused. She picked up the book and found that it had no title, no author's name, and no publisher's information. The cover was made of dark leather, which felt very smooth. Out of curiosity, Clara opened the book. She was shocked to find that the pages were filled with her own future. The book recorded in detail what would happen to her in the next month—from the small things like what she would eat for breakfast every day to the major events like she would receive a job offer from a famous publishing house and her long-lost friend would come to see her. Clara didn't believe it at first, but the next day, everything happened exactly as the book described. She ate the oatmeal for breakfast that the book mentioned, and she received a call from the publishing house in the afternoon. Clara was both excited and scared. She didn't know who the mysterious customer was, and why this book could predict her future. She began to read the book carefully, and found that the book also recorded a terrible event: in two weeks, she would have a car accident on her way home. Please continue this magical realism story, describing Clara's inner struggle between believing the book and resisting fate, the actions she takes to avoid the car accident, the process of her looking for the mysterious customer, and the truth about the book and her future. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "In a world where people's emotions are visible as colored auras, everyone has their own unique aura color. For example, red represents anger, blue represents sadness, yellow represents happiness, and green represents peace. People can judge each other's emotions through the color of the aura, which makes communication between people more direct. But there is an exception—Zoe, a 15-year-old girl who was born with no aura at all. Her body is always surrounded by a blank area, and no one can see her emotions. Because of this, Zoe is considered an outcast in the village. The villagers are afraid of her, thinking that she is a monster without emotions. The children in the village never play with her, and the adults always avoid her when they see her. Zoe has lived in loneliness since she was a child. She also wants to have emotions like other people, and she also wants to be accepted by everyone. One day, when Zoe was walking in the forest outside the village, she met a boy named Eli. Eli was about the same age as Zoe, and he had a bright yellow aura, which meant he was a very happy person. What surprised Zoe was that Eli was not afraid of her. Instead, he walked up to her and smiled. Eli told Zoe that he could see the true meaning behind people's auras, not just their colors. He said that although Zoe had no aura, he could feel that she was a kind and gentle girl with rich emotions. Zoe was very moved. This was the first time someone had accepted her. Eli became Zoe's first friend. He told Zoe that the reason why she had no aura was not because she had no emotions, but because her emotions were too pure and powerful, and the ordinary aura color could not contain them. Please create a story based on this setting, describing the friendship between Zoe and Eli, the changes that happen to Zoe after meeting Eli, the opposition and misunderstanding they face from the villagers, the secret about the aura that they discover together, and how Zoe finally gains the acceptance of the villagers. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "The village of Moonbrook is located at the foot of a mountain, and the villagers mainly make a living by farming. Every year on the night of the Mid-Autumn Festival, the village holds a grand Moon Festival to worship the Moon Goddess. Legend has it that on this night, the Moon Goddess will descend to the mortal world and grant one wish to a worthy person. The villagers all believe in this legend, and every year, they will prepare rich sacrifices and pray devoutly to the Moon Goddess. This year's Moon Festival is coming soon, but the village is facing a severe drought. For three months, there has been no drop of rain. The crops in the fields are withered and yellow, and the rivers have dried up. The villagers are very anxious. If there is no rain soon, they will have no harvest this year, and they will face the danger of starvation. Leo, a 35-year-old poor farmer, is one of the most anxious people in the village. He has a small piece of farmland, and all his crops have withered. He has a wife and two young children to support. He hopes that the Moon Goddess can grant him a wish for rain to save his crops and his family. But Leo is also very worried, because he doesn't know what the Moon Goddess considers 'worthy'. The villagers say that the worthy person must be kind, honest, and selfless. Leo has always been a good person. He often helps his neighbors, and he never takes advantage of others. But he is very ordinary, and he doesn't know if he can be favored by the Moon Goddess. On the night of the Moon Festival, Leo comes to the village square with his family, holding a small basket of the only fruits he has left as a sacrifice. He prays devoutly to the Moon Goddess. Please continue this story, describing the scene of the Moon Festival, the other villagers' wishes and behaviors, the encounter between Leo and the Moon Goddess, the test that the Moon Goddess gives Leo, and whether Leo's wish for rain is finally granted. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Mia is a 16-year-old high school student who loves music but has never had the chance to learn an instrument because her family is poor. During the summer vacation, she helped her mother clean the attic of their old house. In a dusty wooden box in the corner of the attic, she found an old violin. The violin was made of dark brown wood, with some scratches on the surface, but it was still intact. Mia had never seen this violin before, and her mother told her that it belonged to her grandfather, who had passed away before Mia was born. Out of curiosity, Mia picked up the violin, put it on her shoulder, and plucked the strings randomly. She didn't know how to play, so the sound she made was harsh and disorganized. But suddenly, the room began to shake violently, and a bright light appeared on the wall opposite the attic window. The light gradually formed a circular portal, and through the portal, Mia could see a strange world—there were floating islands in the sky, the rivers were filled with glowing water, and the trees were covered with colorful leaves that made musical sounds when the wind blew. Mia realized that this was a world where music was the source of all magic. At this moment, a small creature with wings flew out of the portal and told Mia that she was the 'chosen one' who could save their world, because her grandfather was once the guardian of their world. Please continue this fantasy story, describing Mia's journey into the magical world, the friends she meets there, the enemies she faces, how she learns to play the violin and use music magic, and how she tries to save the magical world from danger. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "It was the winter of 1944, and the Second World War was in full swing. Thomas, a 22-year-old young soldier from the Allied Forces, was stationed on the front line in a small town in France. One day, after a fierce battle, Thomas was ordered to patrol the surrounding area. When he passed a remote cave, he heard a faint groan coming from inside. He cautiously walked into the cave and found a wounded enemy soldier hiding there. The soldier was wearing the uniform of the Axis Powers, his left leg was seriously injured and bleeding continuously, and he looked very weak. Thomas raised his gun instantly, but when he saw the soldier's painful expression, he hesitated. The soldier looked at Thomas with fear and pleading in his eyes. Thomas thought of his own comrades who had been injured in the battle, and his heart softened. Instead of reporting the soldier to his superiors, he took out the first-aid kit he carried with him, treated the soldier's wound, and gave him some food and water. The soldier was very grateful to Thomas and introduced himself as Karl. He didn't say much about his identity, only that he was a ordinary soldier. Thomas didn't ask too much. He told Karl to stay in the cave and recover from his injury, and he would come to deliver food and medicine to him every day. A week later, Karl's injury gradually improved. One day, when Thomas came to the cave again, Karl told him a shocking truth: he was actually the prince of the country he represented, and he had joined the army to experience the battlefield. But he hated the war very much, because it had brought countless sufferings to the people of both sides. Now, his country's senior officials were looking for him everywhere. If he was found, he would be forced to return to the battlefield and continue to fight. Karl begged Thomas to help him escape. Thomas was shocked by this news. He knew that helping an enemy prince escape was a serious crime, and if he was caught, he would be court-martialed. But he also sympathized with Karl's experience and agreed with his view on the war. Please create a story based on this scenario, describing Thomas's inner struggle, the plan they make to help Karl escape, the dangers they encounter during the escape process, and the impact of this incident on both of them and the war situation. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Mr. Henderson is a 65-year-old lighthouse keeper who has watched over the coast of a small fishing village for 40 years. He lives alone in the lighthouse, and his only companions are a black cat and the sound of the waves. The lighthouse is the only guiding light for the fishing boats returning at night, and Mr. Henderson takes his job very seriously. He has witnessed countless storms and saved many fishing boats from danger. One stormy night, the wind was howling, the rain was pouring, and the waves were crashing against the rocks, making a deafening sound. Mr. Henderson was standing on the observation platform of the lighthouse, holding a telescope, carefully observing the sea. Suddenly, he saw a ship with a black sail approaching the shore in the storm. The ship looked very old, with a tattered hull, and it was swaying violently in the waves. Mr. Henderson's heart skipped a beat, because he had heard the old fishermen in the village talk about this ship—a ship called the Black Pearl that had sunk 50 years ago with all 30 crew members on board. According to the legend, the Black Pearl was a pirate ship that carried a lot of treasure. During a fierce storm 50 years ago, it hit the rocks and sank, and no one survived. Since then, there have been rumors that the ghost ship Black Pearl will appear on the sea on stormy nights, and anyone who sees it will be cursed. Mr. Henderson rubbed his eyes, thinking that he was mistaken, but when he looked through the telescope again, the black-sailed ship was still there, and it was getting closer and closer to the shore. He even saw vague figures on the deck of the ship. Please continue this mystery story, describing Mr. Henderson's fear and curiosity, his decision to investigate the ghost ship, the strange things he encounters when approaching the ship, the truth about the Black Pearl's sinking, and whether the curse in the legend is true. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Glacierhaven Village is built near a large glacier, and the villagers can control ice and snow—some use it to make ice sculptures, others use it to store food, and a few can even create ice bridges to cross rivers. Ava, an 11-year-old girl in the village, cannot control any ice or snow. No matter how she tries to freeze water, it remains liquid. The other children tease her, calling her 'the Iceless Girl' and not letting her play in the snow. Ava often sits by the glacier, watching the ice sparkle in the sun and feeling sad. One afternoon, a penguin with black and white feathers waddles up to her. The penguin is the guardian of the glacier, and it tells Ava that her power is not controlling ice and snow, but communicating with the glacier's creatures—penguins, seals, arctic hares, and even the ice spirits. Ava is doubtful at first. The penguin asks her to put her hand on the glacier. When she does, she suddenly hears a series of voices—the seals are telling her that the glacier is melting faster than usual, and the ice spirits are warning that the melting ice will cause a flood soon. Ava's heart fills with excitement. She has finally found her own power. Please continue this story, describing Ava's process of learning to use her power to communicate with glacier creatures, the help she provides to the villagers (such as warning of the melting glacier, preparing for the flood), the changes in the villagers' attitude towards her, the danger the village faces (such as a massive iceberg breaking off and causing a huge flood that threatens the village), and how Ava uses her power to guide the villagers to safety. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "In a world where everyone is assigned a job at birth by the government, people's lives are arranged from the moment they are born. They don't have the right to choose their own careers. Elara is a 16-year-old girl who was assigned to be a 'Memory Keeper' at birth. The job of a Memory Keeper is to store the memories of people who have passed away. When a person dies, their memories are extracted by a special machine and stored in a crystal. The Memory Keepers are responsible for taking care of these crystals and ensuring that the memories are not lost. Elara has been trained as a Memory Keeper since she was a child. She is very good at her job, but she has always felt empty. She doesn't know who her parents are. Her supervisor told her that her parents died in an accident when she was a baby, and their memories were not preserved. One day, when Elara is sorting out the memory crystals, she finds a crystal that is different from the others. The crystal is glowing with a faint purple light, and there is no label on it. Elara is curious. She puts the crystal into the memory viewer, a machine that can play the memories stored in the crystal. To her surprise, the memories in the crystal belong to her mother. In the memories, Elara sees her mother, a beautiful woman with long hair. Her mother tells the story of her and Elara's father: they were rebels who opposed the government's rule of assigning jobs at birth. They wanted to give people the right to choose their own lives. But their rebellion was discovered by the government, and they were forced to go into hiding. Before Elara was born, her mother hid her in an orphanage to protect her. The memory ends with her mother's last wish: she hopes that Elara can live a free life and not be constrained by the government's arrangement. Elara is shocked and sad. She finally knows her identity, and she also knows the secret of her parents. Please continue this story, describing Elara's inner struggle between abiding by the government's rules and fulfilling her parents' wishes, the process of her looking for the truth about her parents' fate, the friends she meets who also oppose the government's rule, the dangers she faces, and her efforts to fight for freedom and the right to choose. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Volcanovale Village is located at the foot of an active volcano, and the villagers can control the heat from the volcano—some use it to cook food, others use it to warm their houses in winter, and a few can even detect changes in the volcano's activity. Owen, a 12-year-old boy in the village, cannot feel any heat from the volcano. No matter how close he gets to the volcano's crater, he only feels cold. The other children mock him, calling him 'the Volcano Cold Boy' and excluding him from activities related to the volcano. Owen often sits on a rock far from the volcano, watching the smoke rise from the crater and feeling lonely. One day, a lizard with red scales crawls onto his hand. The lizard is the guardian of the volcano, and it tells Owen that his power is not controlling volcanic heat, but communicating with the volcano's spirits and predicting volcanic eruptions accurately. It says that his cold feeling is a protection from the volcano's extreme heat, allowing him to get closer to the volcano's core to listen to its warnings. Owen doesn't believe it at first. The lizard asks him to approach the volcano's crater slowly. When he does, he suddenly hears a deep rumbling voice—the volcano's spirit is telling him that a small eruption will happen soon, and a larger one is coming in a few weeks. Owen's eyes widen with excitement. He has found his own power. Please continue this story, describing Owen's learning to use his power to communicate with the volcano's spirit, the help he gives to the villagers (such as evacuating them before the small eruption, preparing for the large eruption), the changes in the villagers' attitude towards him, the danger the village faces (such as the large volcanic eruption triggering lava flows and ash clouds that threaten to bury the village), and how Owen uses his power to guide the villagers to a safe place. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Willowbrook is a small town surrounded by dense forests, where the pace of life is slow and everyone knows each other. For generations, the town has had a strange rule: no one is allowed to walk past the abandoned bakery on Main Street after midnight. The bakery has been closed for 50 years, its windows covered with thick dust, and the signboard at the door is rotten and broken. Rumors about the bakery have been circulating in the town for a long time. It is said that the owner of the bakery, a woman named Martha, was an excellent baker who could make bread that could grant people's wishes. But the bread came at a terrible cost—each wish granted would take away the most precious thing from the wisher. Some people said that a young man once wished for wealth, and after eating Martha's bread, he became rich overnight, but he lost his eyesight the next day; a mother wished for her sick child to recover, and the child got better, but she herself aged 20 years in an instant. Fifty years ago, Martha suddenly disappeared, and the bakery was closed ever since. But many townspeople claim to have seen a figure in white wandering in front of the bakery at midnight, and some have even heard the sound of a rolling pin hitting the counter from inside the bakery. One night, a curious 18-year-old boy named Jake, who had just moved to the town with his family, decided to break the rule and explore the abandoned bakery. He wanted to find out if the rumors were true. Please create a full story based on this setting, describing Jake's exploration of the bakery, the strange things he encounters inside, the truth about Martha and her wish-granting bread, and the choice Jake has to make when he faces the opportunity to make a wish. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Lila, a 17-year-old high school student who loves exploring ancient legends, spent her summer vacation at her grandmother's old house in a quiet rural town. One afternoon, while she was weeding the overgrown backyard, she accidentally dug up a rusty iron key buried under the roots of an old oak tree that had stood there for at least a hundred years. The key was about the length of her index finger, with a strange spiral symbol carved on its handle—a pattern she had never seen in any history books or legend collections she had read. When she showed the key to her grandmother, the old woman's eyes widened with surprise and a hint of unease. She told Lila that the backyard of the house used to be part of an ancient manor called Blackwood Manor, which vanished overnight without a trace a century ago. All the residents of the manor disappeared along with it, and no one knew where they went. Some villagers said the manor was swallowed by the earth due to a curse, while others claimed it was taken away by supernatural beings. Grandmother also mentioned that her own grandmother had told her that the manor had a hidden basement, and only a special key could open its door. Now that Lila had found the key, she couldn't suppress her curiosity. She decided to find the hidden entrance to the basement and uncover the mystery of Blackwood Manor's disappearance. Please continue this story with rich details, including Lila's exploration process, the clues she finds, the dangers she encounters, and the final truth about the manor's disappearance. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "The spaceship Aurora, a long-distance exploration vessel belonging to the Earth Interstellar Exploration Agency, had been on a mission to search for habitable planets outside the solar system for three years. During this period, the entire crew of 12 people entered hibernation to save resources. However, one day, the ship's emergency alarm system was suddenly triggered, waking all the crew from their deep sleep. When Captain Elena Rodriguez and her teammates regained consciousness and walked into the control room, they were shocked to find that half of the ship's systems had failed. The navigation system was malfunctioning, making it impossible to determine their exact position; the life support system was operating at only 60% capacity, and the energy reserve was rapidly decreasing. Through the dim viewport, they saw a desolate uncharted planet floating in the dark space, with a faint blue light flickering on its surface from time to time. The light seemed to be emitted from a specific area on the planet, and it was rhythmic, as if it were a signal. The crew fell into a dilemma: if they stayed on the damaged spaceship, they would eventually run out of energy and die; if they landed on the unknown planet to look for energy sources or help, they would face unpredictable dangers, as they knew nothing about the planet's environment, whether there was oxygen, and whether there were dangerous creatures or natural disasters. Captain Elena, who had rich interstellar exploration experience, decided to lead a small team to land on the planet to explore. Please continue this science fiction story, describing the crew's preparation for landing, the strange environment they encounter on the planet, the mysterious blue light source they find, the alien civilization or supernatural phenomena they may come into contact with, and how they try to repair the spaceship and return to Earth. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Dr. Carter is a 45-year-old scientist who has been studying animal behavior for many years. He has always believed that animals have their own language and intelligence, but humans have not found a way to communicate with them. After 10 years of hard work, Dr. Carter finally invented a machine called the 'Animal Language Translator'. This machine can convert the sounds and movements of animals into human language, allowing humans to understand what animals are saying. The first animal Dr. Carter wants to test the machine on is his pet cat, Mimi. Mimi is a black-and-white cat that Dr. Carter has raised for 5 years. He turns on the machine and puts a small sensor on Mimi's collar. Then he says to Mimi: 'Mimi, can you hear me? Can you talk to me?' To Dr. Carter's surprise, the machine immediately outputs a clear voice: 'Yes, I can hear you. I've been wanting to talk to you for a long time.' Dr. Carter is very excited. He starts chatting with Mimi. During the chat, Mimi tells Dr. Carter a shocking secret that will change the world: animals have been watching humans for centuries, and they have their own society and culture. They have long been aware of human activities that damage the environment and destroy nature, but they have been waiting for the right time to reveal their intelligence to humans. Mimi says that the animal world has decided to contact humans through Dr. Carter, hoping to work with humans to protect the earth. Dr. Carter can't believe his ears. He has been pursuing this moment for a long time, but when the truth comes, he is at a loss. He doesn't know if the world is ready to accept the fact that animals have intelligence, and he doesn't know how to convey this message to the public. Please continue this story, describing Dr. Carter's inner shock and hesitation, the process of him verifying Mimi's words through communicating with other animals, the difficulties he faces when he tries to announce the truth to the world, the reaction of the government, the media and the public, and the cooperation between humans and animals to protect the earth. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Ethan is a 30-year-old librarian who works in a hidden library that only appears to those who are truly lost—whether lost in life, emotion, or faith. The library is located in an alley that no map can mark. Its exterior is inconspicuous, but inside it is spacious and bright, with countless bookshelves stretching to the ceiling, filled with books of all kinds. Ethan has worked here for five years, and he has seen many people come to the library to find comfort or answers. One rainy afternoon, a girl with silver hair walked into the library. She was wearing a tattered coat, her eyes were red and swollen from crying, and she looked extremely haggard. She walked up to Ethan and asked in a trembling voice if there was a book that could erase painful memories. Ethan was stunned, because he knew that such a book really existed in the library—it was hidden in the deepest part of the forbidden area on the third floor. The book was bound in black leather, with no title or author's name. But Ethan also knew the price of this book: erasing painful memories would also take away the related happy memories, and the wisher would lose a part of their own identity. Ethan hesitated whether to tell the girl about the book. He tried to comfort her and asked about her story. The girl, named Luna, told him that she had lost her parents in a car accident a month ago, and the pain of losing them was so great that she couldn't bear it. She just wanted to forget all the memories related to her parents so that she could live normally again. After hearing Luna's story, Ethan was even more tangled. He had to decide whether to help Luna find the book that could erase memories, or try to make her face her pain and get out of the shadow. Please continue this story, describing the conversation between Ethan and Luna, Ethan's inner struggle, the process of them going to the forbidden area to find the book, and the final choice Luna makes. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen",
                "temperature": 0,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "The city of New Ember is a highly developed technological city. In this city, all natural landscapes have been replaced by high-rise buildings, concrete roads, and artificial gardens. The air is filled with the smell of exhaust gas, and the sky is always gray. The people of New Ember are used to this kind of life. They rely on technology for everything, and they have long forgotten what real nature looks like. Jamie is a 12-year-old boy who lives in New Ember. He is different from other children. He likes to read books about nature, and he dreams of seeing real trees, flowers, and birds. One day, when Jamie is walking home from school, he finds a single seed in the middle of a concrete street. The seed is small, brown, and covered with dust. Jamie picks up the seed, feeling a strange connection with it. He takes the seed home, finds a small pot, puts some soil in it, and plants the seed. He waters the seed every day, and takes good care of it. To his surprise, a week later, the seed germinates and grows into a small seedling. Another week later, the seedling grows into a small tree with green leaves. What's even more amazing is that the tree can produce fruit that tastes like childhood memories. When Jamie eats the fruit, he can clearly remember the happy times he spent with his grandfather in the countryside when he was a child—running on the grass, picking wild flowers, and listening to the birds sing. Jamie shares the fruit with his friends. After eating the fruit, his friends also remember the fragments of nature in their memories. They are all shocked and moved. Please create a story based on this setting, describing Jamie's care for the tree, the changes that the tree brings to Jamie and his friends, the opposition from the city government (which considers the tree a 'harmful organism' that violates the city's technological aesthetic), the process of Jamie and his friends protecting the tree, and the impact of the tree on the entire city of New Ember. The word count should be no less than 1200 words."}],
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Honeyglow Village is located near a large beehive, and the villagers can communicate with bees and collect honey easily—some use bees to pollinate crops, others use honey to make food, and a few can even use bee venom to heal certain diseases. Lucas, a 10-year-old boy in the village, is afraid of bees, and they never respond to his calls. Whenever he approaches the beehive, the bees buzz around him angrily. The other children laugh at him, calling him 'the Bee-Fearer' and excluding him from honey-collecting activities. Lucas often stands far away from the beehive, watching the others work with bees and feeling lonely. One morning, a queen bee with golden stripes flies to him and hovers in front of his face. The queen bee is the leader of the beehive, and it tells Lucas that his fear of bees is a sign of his special power—he can communicate with the plants that the bees rely on, and he can ensure that the plants bloom and provide enough nectar for the bees. Lucas is skeptical at first. The queen bee asks him to touch a nearby clover. When he does, he suddenly hears the clover's voice—it is telling him that it needs more sunlight and water to bloom. He also hears the other plants in the area whispering that a drought is coming, which will make them unable to produce nectar. Lucas is overjoyed. He has found his own power. Please continue this story, describing Lucas's process of learning to use his power to communicate with plants, the help he gives to the villagers (such as helping the plants grow, ensuring a steady supply of honey), the changes in the villagers' attitude towards him, the danger the village faces (such as the drought causing the bees to leave and the crops to fail), and how Lucas uses his power to help the plants survive the drought and keep the bees in the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Emberwood Village is built in a forest where the trees have glowing embers on their branches, and the villagers can collect these embers and use them for light and heat—some use them to light their houses, others use them to cook, and a few can even use them to ward off cold spirits. Maya, an 11-year-old girl in the village, cannot collect any embers. Whenever she tries to touch an ember, it goes out immediately. The other children tease her, calling her 'the Ember-Extinguisher' and not letting her near the glowing trees. Maya often sits under a non-glowing tree, watching the embers flicker and feeling sad. One evening, a firefly with glowing red wings flies to her. The firefly is the guardian of the ember trees, and it tells Maya that her power is not collecting embers, but communicating with the cold spirits in the forest and calming them down. It says that the embers go out around her because her power balances the heat of the embers, making the cold spirits less aggressive. Maya is doubtful at first. The firefly asks her to walk into the deeper part of the forest where the cold spirits are most active. When she does, she suddenly hears faint whimpering sounds—the cold spirits are telling her that their home is being destroyed by the excessive heat of the embers, and they are forced to attack the village. Maya's eyes light up. She has finally found her own power. Please continue this story, describing Maya's process of learning to use her power to communicate with cold spirits, the help she provides to the villagers (such as calming the cold spirits, preventing them from attacking the village), the changes in the villagers' attitude towards her, the danger the village faces (such as a group of enraged cold spirits launching a large-scale attack to put out all the embers), and how Maya uses her power to mediate between the villagers and the cold spirits and save the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Coralreef Village is built on a small island surrounded by coral reefs, and the villagers can control coral and use it to build houses and defend the island—some use coral to make strong walls, others use it to trap fish for food, and a few can even make coral grow to block incoming ships. Jack, a 12-year-old boy in the village, cannot control any coral. No matter how he touches the coral reefs, they remain unchanged. The other children mock him, calling him 'the Coralless Boy' and excluding him from island defense activities. Jack often sits on the beach, watching the coral reefs and feeling lonely. One morning, a seahorse with purple scales swims to the shore and stops in front of him. The seahorse is the guardian of the coral reefs, and it tells Jack that his power is not controlling coral, but communicating with the creatures living in the coral reefs—seahorses, clownfish, crabs, and even the coral spirits. Jack doesn't believe it at first. The seahorse asks him to put his hand into the water near the coral reef. When he does, he suddenly hears a series of voices—the clownfish are telling him that a large ship is about to sail into the coral reefs and destroy them, and the coral spirits are warning that the destruction of the reefs will leave the island unprotected from storms. Jack is excited. He has found his own power. Please continue this story, describing Jack's learning to use his power to communicate with coral reef creatures, the help he gives to the villagers (such as warning them of the incoming ship, protecting the coral reefs), the changes in the villagers' attitude towards him, the danger the village faces (such as a hurricane approaching the island after the coral reefs are damaged), and how Jack uses his power to guide the villagers to repair the coral reefs and protect the island from the hurricane. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Duststorm Village is located in a desert oasis, and the villagers can control sand and use it to protect the oasis—some use sand to make barriers around the oasis, others use it to filter water, and a few can even create sandstorms to drive away desert bandits. Emma, a 10-year-old girl in the village, cannot control any sand. Whenever she tries to pick up sand, it slips through her fingers. The other children tease her, calling her 'the Sandless Girl' and not letting her play in the sand. Emma often sits by the oasis's spring, watching the sand dunes and feeling sad. One afternoon, a desert fox with golden fur walks up to her. The fox is the guardian of the oasis, and it tells Emma that her power is not controlling sand, but communicating with the desert's water spirits and finding hidden water sources. It says that her inability to hold sand is because her power is connected to water, which is the opposite of sand. Emma is skeptical at first. The fox asks her to close her eyes and feel the ground under her feet. When she does, she suddenly feels a faint vibration—the water spirits are telling her that the oasis's spring is drying up, and there is a hidden underground river not far from the village. Emma's heart fills with excitement. She has finally found her own special power. Please continue this story, describing Emma's process of learning to use her power to communicate with water spirits, the help she provides to the villagers (such as finding the hidden underground river, saving the oasis's spring), the changes in the villagers' attitude towards her, the danger the village faces (such as a severe sandstorm combined with the drying up of the spring, threatening to make the oasis disappear), and how Emma uses her power to guide the villagers to tap the underground river and save the oasis. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Starfall Village is located on a mountain where shooting stars often fall, and the villagers can collect stardust from the shooting stars and use it to enhance their abilities—some use it to make their strength stronger, others use it to improve their speed, and a few can even use it to heal serious injuries. Liam, an 11-year-old boy in the village, cannot collect any stardust. Whenever a shooting star falls, the stardust passes right through his hands. The other children laugh at him, calling him 'the Stardustless Boy' and excluding him from stardust-collecting activities. Liam often sits on the mountain top, watching the shooting stars and feeling lonely. One night, a shooting star falls near him and turns into a small glowing creature. The creature is a star spirit, and it tells Liam that his power is not collecting stardust, but communicating with the stars and understanding their predictions—he can tell the village's future by observing the stars' positions and movements. Liam doesn't believe it at first. The star spirit asks him to look up at the stars. When he does, he suddenly understands the pattern of the stars—they are predicting that a meteor shower will hit the village soon, and there is also a sign that a rare medicinal herb that can cure the village elder's illness is growing on the other side of the mountain. Liam is overjoyed. He has found his own power. Please continue this story, describing Liam's learning to use his power to communicate with the stars, the help he gives to the villagers (such as finding the medicinal herb, warning of the meteor shower), the changes in the villagers' attitude towards him, the danger the village faces (such as the meteor shower causing fires and destroying houses), and how Liam uses his power to guide the villagers to avoid the meteor shower's impact and put out the fires. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Mushroomglade Village is built in a forest full of giant mushrooms, and the villagers can control the growth of mushrooms—some use them to build houses, others use them to make food, and a few can even use mushroom spores to put enemies to sleep. Zoe, a 10-year-old girl in the village, cannot make any mushrooms grow. No matter how she cares for the mushroom spores, they never germinate. The other children tease her, calling her 'the Mushroomless Girl' and not letting her play in the mushroom forest. Zoe often sits under a giant mushroom cap, watching the others tend to the mushrooms and feeling sad. One morning, a snail with a shell covered in mushroom patterns crawls onto her hand. The snail is the guardian of the mushroom forest, and it tells Zoe that her power is not controlling mushrooms, but communicating with the fungi and bacteria in the soil that help mushrooms grow. She can tell when the soil is lacking nutrients and help improve it to promote mushroom growth. Zoe is doubtful at first. The snail asks her to touch the soil under a giant mushroom. When she does, she suddenly hears a series of tiny voices—the fungi are telling her that the soil is lacking nitrogen, and the bacteria are warning that a harmful mold is spreading in the soil, which will kill the mushrooms. Zoe's eyes light up. She has finally found her own power. Please continue this story, describing Zoe's process of learning to use her power to communicate with soil fungi and bacteria, the help she provides to the villagers (such as improving the soil, eliminating the harmful mold), the changes in the villagers' attitude towards her, the danger the village faces (such as the harmful mold spreading rapidly and threatening to destroy all the mushrooms in the forest), and how Zoe uses her power to stop the mold and save the mushroom forest and the village. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Waterfall Village is built beside a large waterfall, and the villagers can control the flow of the waterfall and use its energy—some use it to turn watermills, others use it to generate power, and a few can even jump through the waterfall to reach a hidden cave. Ethan, a 12-year-old boy in the village, cannot control the waterfall's flow. Whenever he tries to touch the waterfall, the water pushes him away. The other children mock him, calling him 'the Waterfall-Rejected' and excluding him from activities near the waterfall. Ethan often sits on a rock beside the waterfall, listening to the water's roar and feeling lonely. One afternoon, a water snake with silver scales swims up to the shore and stops in front of him. The snake is the guardian of the waterfall, and it tells Ethan that his power is not controlling the waterfall's flow, but understanding the water's memory—he can see the images of what has happened in the waterfall's waters over the years. Ethan doesn't believe it at first. The snake asks him to stare at the waterfall's water. When he does, he suddenly sees images in the water—the village being built beside the waterfall, a group of travelers getting lost and being saved by the villagers, and a hidden treasure hidden behind the waterfall by the village's ancestors. He also sees a warning in the water's memory: the waterfall's rocks are loosening, and it will collapse soon. Ethan is excited. He has found his own power. Please continue this story, describing Ethan's learning to use his power to see the water's memory, the help he gives to the villagers (such as finding the hidden treasure, warning of the waterfall's collapse), the changes in the villagers' attitude towards him, the danger the village faces (such as the waterfall collapsing and causing a flood that threatens to destroy the village), and how Ethan uses his power to guide the villagers to reinforce the waterfall's rocks and evacuate to a safe place. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Sunflower Village is located in a field full of sunflowers that always face the sun, and the villagers can use the sunflowers' energy to enhance their mood and strength—some use it to stay happy even in difficult times, others use it to work longer hours, and a few can even use it to heal emotional wounds. Mia, an 11-year-old girl in the village, cannot feel any energy from the sunflowers. No matter how she stands among them, she remains sad and tired. The other children tease her, calling her 'the Sunflowerless Girl' and not letting her play in the sunflower field. Mia often sits at the edge of the field, watching the sunflowers turn towards the sun and feeling lonely. One morning, a ladybug with orange spots crawls onto her shoulder. The ladybug is the guardian of the sunflower field, and it tells Mia that her power is not absorbing the sunflowers' energy, but communicating with the sun's rays and guiding the sunflowers to grow better. She can tell when the sunflowers need more sunlight and help them adjust their direction to absorb more energy. Mia is skeptical at first. The ladybug asks her to touch a sunflower that is wilting. When she does, she suddenly hears the sunflower's voice—it is telling her that it cannot get enough sunlight because it is blocked by a tall tree. She also hears the other sunflowers whispering that a group of birds is going to eat their seeds soon. Mia's heart fills with excitement. She has finally found her own special power. Please continue this story, describing Mia's process of learning to use her power to communicate with the sun's rays and sunflowers, the help she provides to the villagers (such as moving the blocking tree, driving away the birds), the changes in the villagers' attitude towards her, the danger the village faces (such as a long period of cloudy weather that makes the sunflowers wilt, depriving the villagers of their energy source), and how Mia uses her power to guide the sunflowers to absorb the little sunlight available and help them survive until the sun comes out again. The word count should be no less than 1200 words."}], 
                "stream": True
            },
            {
                "model": "qwen", 
                "temperature": 0, 
                "max_tokens": 20, 
                "messages": [{"role": "user", "content": "Cave dweller Village is built inside a large cave, and the villagers can see in the dark and control the glow of cave crystals—some use it to find their way in the cave, others use it to light up the village, and a few can even use the crystals to detect hidden passages. Ryan, a 10-year-old boy in the village, cannot see in the dark and cannot control the cave crystals. Whenever he enters the dark part of the cave, he has to feel his way around, and the crystals never glow for him. The other children laugh at him, calling him 'the Cave Blind Boy' and excluding him from cave exploration activities. Ryan often stays in the lit part of the cave, watching the others explore the dark passages and feeling sad. One evening, a bat with large ears flies to him and perches on his hand. The bat is the guardian of the cave, and it tells Ryan that his power is not seeing in the dark or controlling crystals, but communicating with the cave's creatures—bats, spiders, mice, and even the cave spirits. He can use their eyes and ears to 'see' and 'hear' in the dark. Ryan doesn't believe it at first. The bat asks him to close his eyes and let the cave's creatures guide him. When he does, he suddenly feels as if he can see the entire cave through the bats' eyes—he sees a hidden passage that leads to a underground spring, and he also sees a group of poisonous snakes approaching the village from the dark part of the cave. Ryan is overjoyed. He has found his own power. Please continue this story, describing Ryan's learning to use his power to communicate with cave creatures, the help he gives to the villagers (such as finding the underground spring, warning of the poisonous snakes), the changes in the villagers' attitude towards him, the danger the village faces (such as the cave's ceiling collapsing in the dark part, threatening to block the village's exit), and how Ryan uses his power to guide the villagers to find a new exit and avoid the collapse. The word count should be no less than 1200 words."}], 
                "stream": True
            }
            ]
        
        for i in range(POST_DATA_COUNT):
            headers = {
                "Content-Type": "application/json",
                "X-Request-Id": ''.join(random.choices('123456789', k=5)),
            }

            future = executor.submit(fetch_post, url, headers, data[i % len(data)])
            futures.append(future)

        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                assert result.get('status') == 200
            except Exception as e:
                print(f"Error: {e}")
                teardown_proxy_balance()

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} seconds")

    log_file = f"{CUR_DIR}/nginx_access_balance.log"
    num_logs = POST_DATA_COUNT
    print("\n=== verifying load balance ===")
    try:
        analysis_result = analyze_balance_concurrent(log_file, num_logs)
        for idx in sorted(analysis_result['prefill_frequency'].keys()):
            count = analysis_result['prefill_frequency'][idx]
            assert num_logs // PREFILL_NUM - 30 <= count <= num_logs // PREFILL_NUM + 30

        for idx in sorted(analysis_result['decode_frequency'].keys()):
            count = analysis_result['decode_frequency'][idx]
            assert num_logs // DECODE_NUM - 30 <= count <= num_logs // DECODE_NUM + 30

    except Exception as e:
        teardown_proxy_balance()
        print(f"\n=== verifying fail: {e} ===")
        raise
    print("\n=== verifying pass ===")
    teardown_proxy_balance()

def analyze_balance_concurrent(log_file, num_logs):
    if not os.path.exists(log_file):
        raise FileNotFoundError(f"log {log_file} does not exist")
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            logs = [line.strip() for line in f if line.strip()]
    except Exception as e:
        raise RuntimeError(f"failed to read log: {e}")
    
    if not logs:
        raise ValueError("empty log")
    
    prefill_freq = defaultdict(int)
    decode_freq = defaultdict(int)
    
    recent_logs = logs[-num_logs:] 
    
    for line in recent_logs:
        try:
            data = parse_log_line(line)
            if not data:
                continue
                
            prefill_val = data.get('prefill_idx')
            decode_val = data.get('decode_idx')
            
            if prefill_val is not None:
                prefill_freq[int(prefill_val)] += 1
            if decode_val is not None:
                decode_freq[int(decode_val)] += 1
        except Exception as e:
            print(f"Error parsing line: {e} (log: {line[:100]}...)")
            continue

    return {
        'prefill_frequency': dict(prefill_freq),
        'decode_frequency': dict(decode_freq)
    }

def parse_log_line(line):

    line = line.strip()
    if not line.startswith("{") or not line.endswith("}"):
        return None  

    line = line[1:-1]  
    parts = []
    current = ""
    in_string = False 

    for char in line:
        if char == '"' and not in_string:
            in_string = True 
        elif char == '"' and in_string:
            in_string = False 
        elif char == "," and not in_string:
            parts.append(current)
            current = ""
        else:
            current += char

    if current:
        parts.append(current)

    result = {}
    for part in parts:
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = key.strip()
        value = value.strip()

        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        elif value.replace(".", "", 1).isdigit():
            value = float(value) if "." in value else int(value)
        result[key] = value

    return result



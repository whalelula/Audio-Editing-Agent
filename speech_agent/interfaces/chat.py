"""Terminal presentation and commands for session execution."""
import argparse
from pathlib import Path
import shlex
import sys
from speech_agent.models.errors import redact_secrets
from speech_agent.models.lifecycle import prepared_model_services
from speech_agent.execution.session_store import SessionStore
from speech_agent.execution.sessions import SessionCoordinator
from speech_agent.interfaces.http import backend

HELP = '''/new [--audio PATH] [--reference-audio PATH]  新建会话
/sessions                 查看会话
/resume ID                恢复会话
/fork                     从当前已结束的一轮分叉
/delete ID                确认后永久删除会话及其文件
/help                     帮助
/exit                     退出
普通文字作为编辑任务；执行中 Ctrl+C 取消本轮。'''


def show_event(value, output):
    item = value.get('event', value)
    kind = item.get('type', '')
    if kind == 'todo/write':
        labels = {'pending': '待执行', 'in_progress': '进行中', 'completed': '已完成'}
        label = f"[子任务 {item.get('session_id', '')} 计划]" if item.get('role') == 'subagent' else '[计划]'
        print(label, file=output, flush=True)
        for index, todo in enumerate(item.get('todos', []), 1):
            print(f"  {index}. [{labels.get(todo['status'], todo['status'])}] {todo['content']}",
                  file=output, flush=True)
    elif kind in {'subagent/start', 'subagent/end'}:
        state = '开始' if kind == 'subagent/start' else '结束'
        print(f"[子任务 {item.get('session_id', '')}] {state} {item.get('reason', '')}", file=output, flush=True)
    elif 'tool' in kind or kind in {'turn/start', 'turn/end'}:
        data = item.get('data', {})
        print(f"[{kind}] {item.get('name', data.get('name', data.get('toolName', '')))}", file=output, flush=True)


def run_chat(args, config, *, input_fn=input, output=None):
    with prepared_model_services(config):
        return _run_prepared_chat(args, config, input_fn=input_fn, output=output)


def _run_prepared_chat(args, config, *, input_fn, output):
    output = output or sys.stdout
    store = SessionStore(getattr(args, 'sessions_dir', None) or config.get('sessions_dir'))
    runtime = SessionCoordinator(store, config, backend_factory=backend)
    active = None

    def show_sessions():
        rows = store.list()
        print(f'会话目录：{store.root}', file=output)
        for row in rows:
            print(f"{row['id']}  {row.get('last_status', 'new')}  {row.get('summary', '')}  "
                  f"updated={row.get('updated_at', '')}", file=output)
        if not rows:
            print('暂无会话。使用 /new 新建。', file=output)

    def activate(session_id):
        nonlocal active
        active = runtime.activate(session_id)
        print(f'当前会话：{session_id}', file=output)

    def event(value):
        show_event(value, output)

    show_sessions()
    print('使用 /new 或 /resume ID；/help 查看命令。', file=output)
    try:
        while True:
            try:
                line = input_fn(f'{active.id if active else "speech"}> ').strip()
                if not line:
                    continue
                if not line.startswith('/'):
                    if active is None:
                        raise ValueError('请先 /new 或 /resume ID')
                    print('[任务] 检查运行环境和模型服务', file=output, flush=True)
                    report = active.execute(line, on_event=event)
                    print(f"状态：{report['status']}；"
                          + ('已更新当前工程' if report['committed'] else '未采用本轮修改，工程已恢复'), file=output)
                    if report.get('output_path'):
                        print(f"{'输出' if report['committed'] else '候选'}：{report['output_path']}", file=output)
                    if report.get('error'):
                        print(report['error'], file=output)
                    continue
                words = shlex.split(line)
                command = words[0]
                if command == '/exit' and len(words) == 1:
                    break
                if command == '/help' and len(words) == 1:
                    print(HELP, file=output)
                elif command == '/sessions' and len(words) == 1:
                    show_sessions()
                elif command == '/new':
                    parser = argparse.ArgumentParser(prog='/new', exit_on_error=False)
                    parser.add_argument('--audio', type=Path)
                    parser.add_argument('--reference-audio', type=Path)
                    options = parser.parse_args(words[1:])
                    session_id = runtime.create(audio=options.audio, reference_audio=options.reference_audio,
                                              render_limits=config.get('render_limits'))
                    activate(session_id)
                elif command == '/resume' and len(words) == 2:
                    activate(words[1])
                elif command == '/fork' and len(words) == 1:
                    if active is None:
                        raise ValueError('没有当前会话')
                    child_id = active.fork()
                    activate(child_id)
                elif command == '/delete' and len(words) == 2:
                    session_id = words[1]
                    metadata = store.metadata(session_id)
                    print(f'永久删除 {store.path(session_id)}（工程、候选和输出），以及 '
                          f"{store.root / 'dsh-sessions'} 中 {metadata['dsh_session_id']} 及其子 Agent 记录；"
                          '保留独立分支、共享附件和外部输入。', file=output)
                    if input_fn('输入 yes 确认：').strip() != 'yes':
                        print('已取消删除。', file=output)
                        continue
                    runtime.delete(session_id)
                    active = runtime.active
                    print(f'已删除：{session_id}', file=output)
                else:
                    raise ValueError('未知命令或参数不正确；使用 /help')
            except (EOFError, KeyboardInterrupt, StopIteration):
                break
            except SystemExit:
                # argparse help/usage must not terminate the conversation.
                continue
            except Exception as exc:
                print(redact_secrets(str(exc), config), file=output)
    finally:
        runtime.close()
    return 0

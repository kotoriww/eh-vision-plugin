package LANraragi::Plugin::Metadata::HighHeelCN;

use v5.36;
use strict;
use warnings;
use utf8;

use Mojo::UserAgent;

use LANraragi::Utils::Logging qw(get_plugin_logger);

sub plugin_info {

    return (
        name        => "鞋履分类识别（EH Web 模型）",
        type        => "metadata",
        namespace   => "highheelcn",
        author      => "Trae",
        version     => "5.0",
        description =>
          "把整个压缩包直接上传到 EH Web 端，由 Web 端完成解包、无鞋门控与属性推理，并返回档案级标签。"
          . "插件只需填写 EH Web 地址与访问 Token；Token 在 Web 端「设置 → PM 插件访问」中生成，可随时轮换。"
          . "跟高标签 <b>中跟/高跟/超高跟</b> 三选一，整档只打命中过的<b>最高</b>一档；"
          . "<b>木履</b>、<b>鱼嘴</b>、<b>一字带</b>（凉鞋基准）为独立标签可共存；"
          . "<b>半包鞋型</b>、<b>全包鞋型</b> 仅在存在跟高标签时才打；"
          . "透明/非透明 仅作内部特征防误判，不出标签。"
          . "对应标签：女性:识别中跟 / 女性:识别高跟 / 女性:识别超高跟 / 女性:识别木履 / "
          . "女性:识别鱼嘴 / 女性:识别一字带 / 女性:识别半包鞋型 / 女性:识别全包鞋型。"
          . "<br/><i class='fa fa-exclamation-circle'></i> 需要 EH Web 服务（webapp/app.py，默认 8000 端口）对 LANraragi 容器可达。",
        parameters => [
            { type => "string", desc => "EH Web 服务地址，默认 http://127.0.0.1:8000（LANraragi 在 Docker 中时请填宿主机局域网 IP，如 http://192.168.1.100:8000）" },
            { type => "string", desc => "访问 Token，在 EH Web 端「设置 → PM 插件访问」中生成后填入" },
        ],
        cooldown => 2
    );
}

sub get_tags {

    shift;
    my $lrr_info = shift;
    my ( $web_url, $token ) = @_;

    my $logger = get_plugin_logger();

    # ---------- 参数处理 ----------
    $web_url //= "";
    $token   //= "";
    s/^\s+|\s+$//g for ( $web_url, $token );

    $web_url = "http://127.0.0.1:8000" if $web_url eq "";
    die "EH Web 地址必须以 http:// 或 https:// 开头。\n"
      unless $web_url =~ m{^https?://};
    die "插件未配置访问 Token，请先在 EH Web 端「设置 → PM 插件访问」中生成并填入。\n"
      if $token eq "";

    $web_url =~ s{/+$}{};
    my $api_url = "$web_url/api/pm/archive";

    my $file = $lrr_info->{file_path} // "";
    die "找不到档案文件路径。\n" unless $file ne "" && -e $file;

    # ---------- 上传整个压缩包 ----------
    my $ua = Mojo::UserAgent->new;
    $ua->transactor->name("LANraragi-HighHeelCN/5.0");
    $ua->connect_timeout(10);
    $ua->inactivity_timeout(300);
    $ua->request_timeout(600);

    my %headers = (
        Accept        => "application/json",
        Authorization => "Bearer $token",
    );

    my $title = $lrr_info->{archive_title} // $file;
    $logger->info("上传压缩包到 EH Web 识别：$title");

    my $tx = $ua->post(
        $api_url => \%headers => form => {
            archive => { file => $file }
        }
    );
    my $err = $tx->error;
    if ( $err && !$err->{code} ) {
        die "连接 EH Web 失败或超时（请确认服务已启动且未在训练阻塞）："
          . ( $err->{message} // "未知网络错误" ) . "\n";
    }
    my $res = $tx->result;

    if ( $res->code == 401 ) {
        die "EH Web 拒绝访问（HTTP 401）：Token 无效或已被重新生成，请在 Web 端复制最新 Token。\n";
    }
    if ( $res->code == 503 ) {
        die "EH Web 正在训练占用显卡（HTTP 503），请等待训练完成后重试。\n";
    }

    unless ( $res->is_success ) {
        my $body = $res->body // "";
        $body = substr( $body, 0, 300 );
        die "EH Web 识别失败（HTTP " . $res->code . "）：$body\n";
    }

    my $json = eval { $res->json };
    unless ( ref $json eq "HASH" && $json->{ok}
        && ( !defined $json->{tags} || ref $json->{tags} eq "ARRAY" )
        && ( !defined $json->{hits} || ref $json->{hits} eq "HASH" ) ) {
        die "EH Web 返回格式异常。\n";
    }

    my @tags = @{ $json->{tags} // [] };
    my $hits = $json->{hits} // {};

    $logger->info(
        "识别完成：分析 " . ( $json->{analyzed} // 0 ) . "/" . ( $json->{total} // 0 )
          . " 张，跳过 " . ( $json->{skipped} // 0 ) . " 张；命中 "
          . join( "、", map { "$_ " . ( $hits->{$_} // 0 ) . " 张" } sort keys %$hits )
          . "。"
    );

    if (@tags) {
        my $tag_str = join( ", ", @tags );
        $logger->info("添加标签：$tag_str");
        return ( tags => $tag_str );
    }

    $logger->info("未命中任何需要打标签的类别。");
    return ();
}

1;
